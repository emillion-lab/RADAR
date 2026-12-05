"""RADAR fetch: pulls historical market data and event calendars into data/raw.

Runs in GitHub Actions (the runner has open internet). Never fails the job:
every source is tried, and the result of each goes to data/raw/fetch.log,
which is rewritten after every source so a killed run still leaves a trace.

FRED is not used: it times out from GitHub runners (checked 05.12.2026).
BLS pages answer 403 to plain requests, so they go through curl_cffi
(browser impersonation) and then the Wayback Machine as a fallback.
"""
import datetime as dt
import html as htmllib
import json
import os
import re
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
    for _ in range(tries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': UA, 'Accept': '*/*'})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2)
    raise last


def get_browser(url, timeout=30):
    """Fetch like a real Chrome (curl_cffi ships with yfinance)."""
    from curl_cffi import requests as creq
    r = creq.get(url, impersonate='chrome', timeout=timeout)
    if r.status_code != 200:
        raise RuntimeError(f'HTTP {r.status_code}')
    return r.content


def save(name, data):
    with open(os.path.join(OUT, name), 'wb') as f:
        f.write(data)


def text_of(raw):
    t = raw.decode('utf-8', 'ignore')
    t = re.sub(r'(?is)<(script|style).*?</\1>', ' ', t)
    t = re.sub(r'<[^>]+>', ' ', t)
    t = htmllib.unescape(t)
    for ch in '‐‑‒–—−':
        t = t.replace(ch, '-')
    return re.sub(r'\s+', ' ', t.replace('\xa0', ' ')).strip()


# 1) Yahoo via yfinance: daily since 2010, hourly for the last ~2 years
DAILY = [('GC=F', 'gold'), ('BTC-USD', 'btc'), ('^GSPC', 'spx'), ('EURUSD=X', 'eurusd'),
         ('ETH-USD', 'eth'), ('SI=F', 'silver'), ('ES=F', 'es'), ('^TNX', 'tnx'),
         ('^FVX', 'fvx'), ('^IRX', 'irx'), ('CL=F', 'oil'), ('DX-Y.NYB', 'dxy'),
         ('^VIX', 'vix')]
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
    # long history for the cycle scale (S&P 500 since 1950)
    for t, name, start in [('^GSPC', 'spx_long', '1950-01-01')]:
        try:
            df = yh(t, start=start, interval='1d')
            if df is None or df.empty:
                raise RuntimeError('empty')
            df[['Close']].to_csv(f'{OUT}/yh_{name}_1d.csv')
            log(f'OK   yahoo long {t} rows={len(df)}')
        except Exception as e:  # noqa: BLE001
            log(f'FAIL yahoo long {t} {e}')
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

# 2) Fed meeting calendars + every policy statement linked from them
pages = {'fomc_current.html': 'https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm'}
for y in range(2014, 2021):
    pages[f'fomc_{y}.html'] = f'https://www.federalreserve.gov/monetarypolicy/fomchistorical{y}.htm'
links = set()
for name, url in pages.items():
    try:
        d = get(url)
        save(name, d)
        found = set(re.findall(r'monetary(20\d{6})a\.htm', d.decode('utf-8', 'ignore')))
        links |= found
        log(f'OK   {name} {len(d)}b links={len(found)}')
    except Exception as e:  # noqa: BLE001
        log(f'FAIL {name} {e}')

RANGE = re.compile(r'target range for the federal funds rate\s*,?\s*(?:by\s+[\d/\- ]+percentage points?\s*,?\s*)?'
                   r'(?:at|to|of)\s+(\d[\d\-/]*)\s+to\s+(\d[\d\-/]*)\s+percent', re.I)
ACTION = re.compile(r'decided to (raise|lower|maintain|keep|reduce|increase)', re.I)


def statement_body(txt):
    i = txt.find('For release at')
    body = txt[i if i >= 0 else 0:]
    for end in ('Implementation Note', 'For media inquiries', 'Last Update'):
        j = body.find(end)
        if j > 0:
            body = body[:j]
    return body[:6000]


rows = []
for d8 in sorted(links):
    url = f'https://www.federalreserve.gov/newsevents/pressreleases/monetary{d8}a.htm'
    try:
        txt = text_of(get(url))
        m = RANGE.search(txt)
        a = ACTION.search(txt)
        rows.append({'date': f'{d8[:4]}-{d8[4:6]}-{d8[6:]}', 'url': url,
                     'action': a.group(1).lower() if a else '',
                     'lo': m.group(1) if m else '', 'hi': m.group(2) if m else '',
                     'snippet': txt[max(0, (m.start() if m else 0) - 160):(m.end() if m else 300)],
                     'text': statement_body(txt)})
    except Exception as e:  # noqa: BLE001
        rows.append({'date': d8, 'url': url, 'action': 'ERROR', 'lo': '', 'hi': '', 'snippet': str(e)})
    time.sleep(0.3)
with open(os.path.join(OUT, 'fomc_statements.json'), 'w', encoding='utf-8') as f:
    json.dump(rows, f, indent=1, ensure_ascii=False)
log(f'OK   statements {len(rows)} parsed={sum(1 for r in rows if r["lo"])}')

# 3) CPI release dates: BLS archive (browser-like), then Wayback copy
for name, url in [('bls_cpi_archive.html', 'https://www.bls.gov/bls/news-release/cpi.htm'),
                  ('bls_cpi_schedule.html', 'https://www.bls.gov/schedule/news_release/cpi.htm')]:
    ok = False
    for how, fn in [('browser', lambda u=url: get_browser(u)),
                    ('wayback', lambda u=url: get('https://web.archive.org/web/2026id_/' + u, tries=1, timeout=40))]:
        try:
            d = fn()
            if b'Consumer Price Index' not in d:
                raise RuntimeError('page without CPI text')
            save(name, d)
            log(f'OK   {name} via {how} {len(d)}b')
            ok = True
            break
        except Exception as e:  # noqa: BLE001
            log(f'FAIL {name} via {how} {e}')
    if not ok:
        log(f'MISS {name}')

# 4) CPI values: BLS API v2 without key (10 years per query), DBnomics as fallback
SERIES = {'CUSR0000SA0': 'cpi', 'CUSR0000SA0L1E': 'core'}
for sid, short in SERIES.items():
    got = False
    try:
        out = []
        for a, b in [(2012, 2021), (2022, 2026)]:
            body = json.dumps({'seriesid': [sid], 'startyear': str(a), 'endyear': str(b)}).encode()
            req = urllib.request.Request('https://api.bls.gov/publicAPI/v2/timeseries/data/', data=body,
                                         headers={'Content-Type': 'application/json', 'User-Agent': UA})
            with urllib.request.urlopen(req, timeout=40) as r:
                js = json.loads(r.read())
            if js.get('status') != 'REQUEST_SUCCEEDED':
                raise RuntimeError(js.get('message'))
            for o in js['Results']['series'][0]['data']:
                if o['period'].startswith('M') and o['period'] != 'M13':
                    out.append((f"{o['year']}-{o['period'][1:]}", o['value']))
        out.sort()
        save(f'cpi_{short}.csv', ('month,value\n' + '\n'.join(f'{m},{v}' for m, v in out) + '\n').encode())
        log(f'OK   bls api {sid} {len(out)}')
        got = True
    except Exception as e:  # noqa: BLE001
        log(f'FAIL bls api {sid} {e}')
    if not got:
        try:
            js = json.loads(get(f'https://api.db.nomics.world/v22/series/BLS/cu/{sid}?observations=1', tries=1, timeout=40))
            doc = js['series']['docs'][0]
            pairs = [(p, v) for p, v in zip(doc['period'], doc['value']) if v not in (None, 'NA')]
            save(f'cpi_{short}.csv', ('month,value\n' + '\n'.join(f'{p},{v}' for p, v in pairs) + '\n').encode())
            log(f'OK   dbnomics {sid} {len(pairs)}')
        except Exception as e:  # noqa: BLE001
            log(f'FAIL dbnomics {sid} {e}')

# 5) Gold: long monthly history (monthly averages since 1833) for the cycle scale
try:
    d = get('https://raw.githubusercontent.com/datasets/gold-prices/main/data/monthly.csv', tries=2, timeout=40)
    save('dh_gold_monthly.csv', d)
    log(f'OK   dh_gold_monthly.csv {len(d)}b')
except Exception as e:  # noqa: BLE001
    log(f'FAIL dh_gold_monthly.csv {e}')

log('done')
