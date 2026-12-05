"""RADAR fetch: pulls historical market data and event calendars into data/raw.

Runs in GitHub Actions (the runner has open internet). Never fails the job:
every source is tried, and the result of each goes to data/raw/fetch.log.
"""
import datetime as dt
import json
import os
import time
import urllib.request

OUT = 'data/raw'
os.makedirs(OUT, exist_ok=True)
LOG = []
UA = ('Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 '
      '(KHTML, like Gecko) Chrome/124.0 Safari/537.36')


def log(msg):
    print(msg, flush=True)
    LOG.append(msg)


def get(url, tries=3):
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': UA, 'Accept': '*/*'})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(3 * (i + 1))
    raise last


def save(name, data):
    with open(os.path.join(OUT, name), 'wb') as f:
        f.write(data)


# 1) FRED daily/monthly series (no API key needed for fredgraph.csv)
FRED = ['CBBTCUSD', 'CBETHUSD', 'SP500', 'NASDAQCOM', 'VIXCLS', 'DGS10', 'DGS2',
        'DEXUSEU', 'DTWEXBGS', 'DCOILWTICO', 'DFEDTARU', 'DFEDTARL',
        'CPIAUCSL', 'CPILFESL', 'UNRATE']
for s in FRED:
    try:
        d = get(f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}&cosd=2010-01-01')
        save(f'fred_{s}.csv', d)
        log(f'OK   fred {s} {len(d)}b')
    except Exception as e:  # noqa: BLE001
        log(f'FAIL fred {s} {e}')

# 2) Yahoo via yfinance: gold & co daily, plus hourly (last ~730 days)
DAILY = [('GC=F', 'gold'), ('SI=F', 'silver'), ('BTC-USD', 'btc'), ('ETH-USD', 'eth'),
         ('^GSPC', 'spx'), ('ES=F', 'es'), ('EURUSD=X', 'eurusd'), ('^TNX', 'tnx'),
         ('CL=F', 'oil'), ('DX-Y.NYB', 'dxy')]
HOURLY = [('GC=F', 'gold'), ('BTC-USD', 'btc'), ('ETH-USD', 'eth'), ('ES=F', 'es'),
          ('EURUSD=X', 'eurusd')]
try:
    import pandas as pd
    import yfinance as yf

    def flat(df):
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df

    for t, name in DAILY:
        try:
            df = flat(yf.download(t, start='2010-01-01', interval='1d',
                                  progress=False, auto_adjust=False))
            if df is None or df.empty:
                raise RuntimeError('empty')
            df.to_csv(f'{OUT}/yh_{name}_1d.csv')
            log(f'OK   yahoo 1d {t} rows={len(df)}')
        except Exception as e:  # noqa: BLE001
            log(f'FAIL yahoo 1d {t} {e}')
        time.sleep(2)
    for t, name in HOURLY:
        try:
            df = flat(yf.download(t, period='729d', interval='1h',
                                  progress=False, auto_adjust=False))
            if df is None or df.empty:
                raise RuntimeError('empty')
            df.to_csv(f'{OUT}/yh_{name}_1h.csv')
            log(f'OK   yahoo 1h {t} rows={len(df)}')
        except Exception as e:  # noqa: BLE001
            log(f'FAIL yahoo 1h {t} {e}')
        time.sleep(2)
except Exception as e:  # noqa: BLE001
    log(f'FAIL yfinance import {e}')

# 3) Gold fallbacks (only used if Yahoo gold failed)
for name, url in [('stooq_xauusd.csv', 'https://stooq.com/q/d/l/?s=xauusd&i=d'),
                  ('dh_gold_daily.csv', 'https://raw.githubusercontent.com/datasets/gold-prices/main/data/daily.csv')]:
    try:
        d = get(url)
        save(name, d)
        log(f'OK   {name} {len(d)}b')
    except Exception as e:  # noqa: BLE001
        log(f'FAIL {name} {e}')

# 4) Fed meeting calendars (current + historical pages)
pages = {'fomc_current.html': 'https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm'}
for y in range(2014, 2021):
    pages[f'fomc_{y}.html'] = f'https://www.federalreserve.gov/monetarypolicy/fomchistorical{y}.htm'
# 5) BLS CPI release archive + current schedule
pages['bls_cpi_archive.html'] = 'https://www.bls.gov/bls/news-release/cpi.htm'
pages['bls_cpi_schedule.html'] = 'https://www.bls.gov/schedule/news_release/cpi.htm'
for name, url in pages.items():
    try:
        d = get(url)
        save(name, d)
        log(f'OK   {name} {len(d)}b')
    except Exception as e:  # noqa: BLE001
        log(f'FAIL {name} {e}')
    time.sleep(1)

stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
with open(os.path.join(OUT, 'fetch.log'), 'w', encoding='utf-8') as f:
    f.write(f'fetch {stamp}\n' + '\n'.join(LOG) + '\n')
with open(os.path.join(OUT, 'manifest.json'), 'w', encoding='utf-8') as f:
    json.dump({'fetched': stamp, 'files': sorted(os.listdir(OUT))}, f, indent=1)
print('done')
