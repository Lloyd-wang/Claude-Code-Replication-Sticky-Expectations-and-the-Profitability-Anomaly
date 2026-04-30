"""
Pull CRSP, Compustat, and Fama-French/Carhart factor data from WRDS, and link
the I/B/E/S panel to PERMNO/GVKEY using iclink_updated.

Outputs (under cache/):
  ibes_link.parquet     : ibes_panel + PERMNO + GVKEY (only valid links)
  crsp_msf.parquet      : monthly returns, prices, shrout, exch
  comp_funda.parquet    : annual fundamentals (oancf, at, prcc_f, fyear, datadate)
  comp_fundq_rdq.parquet: quarterly RDQ + fyear/fyr for fyear announcement timing
  ff_factors.parquet    : monthly FF3+UMD factors
"""
import os
import time
import numpy as np
import pandas as pd
import wrds

ROOT = '/Users/user/Desktop/replication'
CACHE = f'{ROOT}/cache'
DATA = f'{ROOT}/data'

USER = os.environ.get('WRDS_USERNAME')  # set in shell, or rely on ~/.pgpass


def load_iclink():
    print('Loading iclink_updated...')
    ic = pd.read_stata(f'{DATA}/iclink_updated.dta')
    ic.columns = [c.lower() for c in ic.columns]
    ic = ic.dropna(subset=['permno'])
    # Keep best-quality matches (SCORE 0,1,2). 6 = unmatched in updates.
    ic = ic[ic['score'] <= 2]
    ic['permno'] = ic['permno'].astype(int)
    print(f'  iclink: {len(ic):,} links')
    return ic[['ticker', 'permno', 'sdate', 'edate']]


def link_ibes(panel, ic):
    """Merge IBES panel with iclink to get PERMNO. The link must be valid at the
    earliest forecast time, conservatively at PENDS."""
    print('Linking IBES to PERMNO...')
    p = panel.copy()
    p = p.rename(columns={'TICKER': 'ticker'})
    # cross-join via merge then filter by date window
    m = p.merge(ic, on='ticker', how='left')
    valid = (m['PENDS'] >= m['sdate']) & (m['PENDS'] <= m['edate'])
    # Allow valid even if window is offset slightly
    m = m[valid | m['permno'].isna()]
    m = m.dropna(subset=['permno'])
    # Drop dups (TICKER, PENDS) — keep first
    m = m.sort_values(['ticker', 'PENDS', 'permno']).drop_duplicates(['ticker', 'PENDS'], keep='first')
    m['permno'] = m['permno'].astype(int)
    print(f'  matched: {len(m):,} rows  (vs {len(p):,} input)')
    return m


def pull_crsp(db, permnos):
    print('Pulling CRSP monthly...')
    t = time.time()
    plist = ','.join(str(int(x)) for x in sorted(set(permnos)))
    sql = f"""
        SELECT permno, date, ret, retx, prc, shrout, cfacshr, cfacpr
        FROM crsp.msf
        WHERE permno IN ({plist})
          AND date >= '1985-01-01' AND date <= '2018-12-31'
    """
    msf = db.raw_sql(sql, date_cols=['date'])
    print(f'  msf rows: {len(msf):,}  ({time.time()-t:.1f}s)')
    # Get share codes / exchange codes
    sql2 = f"""
        SELECT permno, namedt, nameendt, shrcd, exchcd, siccd
        FROM crsp.msenames
        WHERE permno IN ({plist})
    """
    names = db.raw_sql(sql2, date_cols=['namedt', 'nameendt'])
    print(f'  msenames: {len(names):,}')
    msf = msf.merge(names, on='permno', how='left')
    valid = (msf['date'] >= msf['namedt']) & (msf['date'] <= msf['nameendt'])
    msf = msf[valid].drop_duplicates(['permno', 'date']).copy()
    return msf


def pull_compustat(db, permnos):
    print('Pulling Compustat ccmxpf_lnkhist for GVKEY mapping...')
    t = time.time()
    plist = ','.join(str(int(x)) for x in sorted(set(permnos)))
    sql_link = f"""
        SELECT lpermno AS permno, gvkey, linkdt, linkenddt, linktype, linkprim
        FROM crsp.ccmxpf_lnkhist
        WHERE lpermno IN ({plist})
          AND linktype IN ('LU','LC')
          AND linkprim IN ('P','C')
    """
    link = db.raw_sql(sql_link, date_cols=['linkdt', 'linkenddt'])
    print(f'  link rows: {len(link):,}')
    gvkeys = link['gvkey'].dropna().unique().tolist()
    glist = ','.join("'" + g + "'" for g in gvkeys)

    print('Pulling Compustat funda...')
    sql_a = f"""
        SELECT gvkey, datadate, fyear, fyr, oancf, at, prcc_f, csho, ib, ni
        FROM comp.funda
        WHERE gvkey IN ({glist})
          AND indfmt='INDL' AND datafmt='STD' AND popsrc='D' AND consol='C'
          AND datadate >= '1985-01-01' AND datadate <= '2017-12-31'
    """
    funda = db.raw_sql(sql_a, date_cols=['datadate'])
    print(f'  funda rows: {len(funda):,}  ({time.time()-t:.1f}s)')

    print('Pulling Compustat fundq for rdq...')
    sql_q = f"""
        SELECT gvkey, datadate, fyearq, fqtr, rdq
        FROM comp.fundq
        WHERE gvkey IN ({glist})
          AND indfmt='INDL' AND datafmt='STD' AND popsrc='D' AND consol='C'
          AND datadate >= '1985-01-01' AND datadate <= '2017-12-31'
    """
    fundq = db.raw_sql(sql_q, date_cols=['datadate', 'rdq'])
    print(f'  fundq rows: {len(fundq):,}')

    return link, funda, fundq


def pull_factors(db):
    print('Pulling FF + UMD factors...')
    sql = """
        SELECT date, mktrf, smb, hml, umd, rf
        FROM ff.factors_monthly
        WHERE date >= '1985-01-01' AND date <= '2018-12-31'
    """
    ff = db.raw_sql(sql, date_cols=['date'])
    print(f'  ff rows: {len(ff):,}')
    return ff


def main():
    panel = pd.read_parquet(f'{CACHE}/ibes_panel.parquet')
    ic = load_iclink()
    linked = link_ibes(panel, ic)
    linked.to_parquet(f'{CACHE}/ibes_link.parquet')
    print(f'Saved {CACHE}/ibes_link.parquet')

    db = wrds.Connection(wrds_username=USER) if USER else wrds.Connection()
    permnos = linked['permno'].unique()
    print(f'\n{len(permnos):,} unique permnos')

    msf = pull_crsp(db, permnos)
    msf.to_parquet(f'{CACHE}/crsp_msf.parquet')

    link, funda, fundq = pull_compustat(db, permnos)
    link.to_parquet(f'{CACHE}/ccm_link.parquet')
    funda.to_parquet(f'{CACHE}/comp_funda.parquet')
    fundq.to_parquet(f'{CACHE}/comp_fundq_rdq.parquet')

    ff = pull_factors(db)
    ff.to_parquet(f'{CACHE}/ff_factors.parquet')

    db.close()
    print('Done.')


if __name__ == '__main__':
    main()
