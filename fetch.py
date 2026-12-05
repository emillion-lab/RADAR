"""RADAR fetch: pulls historical market data and event calendars into data/raw.

Runs in GitHub Actions (the runner has open internet). Never fails the job:
every source is tried, and the result of each goes to data/raw/fetch.log,
which is rewritten after every source so a killed run still leaves a trace.
"""
import datetime as dt
import json
import os
import time
import urllib.request

OUT = 'data/raw'
os.makedirs(OUT, exist_ok=True)
LOG = []
T0 = time.time()
UA = ('Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 '
      '(KHTML, like Gecko) Chrome/124.0 Safari/537.36')


def flush():
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
    with open(os.path.join(OUT, 'fetch.log'), 'w', encoding='utf-8') as f:
        f.write(f'fetch {stamp}\n' + '\n'.join(LOG) + '\n')
    with open(os.path.join(OUT, 'manifest.json'), 'w', encoding='utf-8') as f:
        json.dump({'fetched': stamp, 'files': sorted(os.listdir(OUT))}, f, indent=1)


def log(msg):
    msg = f'[{int(time.time() - T0):4d}s] {msg}'
    print(msg, flush=True)
    LOG.append(msg)
    flush()


def get(url, tries=2, timeout=25):
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': UA, 'Accept': '*/*'})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2)
    raise last


def save(name, data):
    with open(os.path.join(OUT, name), 'wb') as f:
        f.write(data)


# 1) Yahoo via yfinance: daily since 2010, hourly for the last ~2 years
DAILY = [('GC=F', 'gold'), ('BTC-USD', 'btc'), ('^GSPC', 'spx'), ('EURUSD=X', 'eurusd'),
         ('ETH-USD', 'eth'), ('SI=F', 'silver'), ('ES=F', 'es'), ('^TNX', 'tnx'),
         ('CL=F', 'oil'), ('DX-Y.NYB', 'dxy'), ('^VIX', 'vix')]
HOURLY = [('BTC-USD', 'btc'), ('GC=F', 'gold'), ('ES=F', 'es'), ('EURUSD=X', 'eurusd'),
          ('ETH-USD', 'eth')]
try:
    import pandas as pd
    import yfinance as yf

    def flat(df):
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df

    def yh(ticker, **kw):
        return flat(yf.download(ticker, progress=False, auto_adjust=False,
                                threads=False, timeout=30, **kw))

    for t, name in DAILY:
        try:
            df = yh(t, start='2010-01-01', interval='1d')
            if df is None or df.empty:
                raise RuntimeError('empty')
            df.to_csv(f'{OUT}/yh_{name}_1d.csv')
            log(f'OK   yahoo 1d {t} rows={len(df)} last={df.index[-1]}')
        except Exception as e:  # noqa: BLE001
            log(f'FAIL yahoo 1d {t} {e}')
        time.sleep(1)
    for t, name in HOURLY:
        try:
            df = yh(t, period='729d', interval='1h')
            if df is None or df.empty:
                raise RuntimeError('empty')
            df.to_csv(f'{OUT}/yh_{name}_1h.csv')
            log(f'OK   yahoo 1h {t} rows={len(df)}')
        except Exception as e:  # noqa: BLE001
            log(f'FAIL yahoo 1h {t} {e}')
        time.sleep(1)
except Exception as e:  # noqa: BLE001
    log(f'FAIL yfinance import {e}')

# 2) Fed meeting calendars (current + historical pages) and BLS CPI dates
pages = {'fomc_current.html': 'https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm'}
for y in range(2014, 2021):
    pages[f'fomc_{y}.html'] = f'https://www.federalreserve.gov/monetarypolicy/fomchistorical{y}.htm'
pages['bls_cpi_archive.html'] = 'https://www.bls.gov/bls/news-release/cpi.htm'
pages['bls_cpi_schedule.html'] = 'https://www.bls.gov/schedule/news_release/cpi.htm'
for name, url in pages.items():
    try:
        d = get(url)
        save(name, d)
        log(f'OK   {name} {len(d)}b')
    except Exception as e:  # noqa: BLE001
        log(f'FAIL {name} {e}')

# 3) FRED (no key). Stop trying after two failures in a row: it may block the runner.
FRED = ['DFEDTARU', 'DFEDTARL', 'CPIAUCSL', 'CPILFESL', 'DGS2', 'DGS10', 'VIXCLS',
        'CBBTCUSD', 'SP500', 'DEXUSEU', 'DTWEXBGS', 'DCOILWTICO', 'UNRATE']
fails = 0
for s in FRED:
    if fails >= 2:
        log(f'SKIP fred {s} (FRED not answering)')
        continue
    try:
        d = get(f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}&cosd=2010-01-01', tries=1)
        save(f'fred_{s}.csv', d)
        log(f'OK   fred {s} {len(d)}b')
        fails = 0
    except Exception as e:  # noqa: BLE001
        log(f'FAIL fred {s} {e}')
        fails += 1

# 4) Gold fallbacks
for name, url in [('stooq_xauusd.csv', 'https://stooq.com/q/d/l/?s=xauusd&i=d'),
                  ('dh_gold_daily.csv', 'https://raw.githubusercontent.com/datasets/gold-prices/main/data/daily.csv')]:
    try:
        d = get(url, tries=1)
        save(name, d)
        log(f'OK   {name} {len(d)}b')
    except Exception as e:  # noqa: BLE001
        log(f'FAIL {name} {e}')

log('done')
