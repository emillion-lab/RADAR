"""RADAR analyze: event study over historical market data.

Reads data/raw (written by fetch.py) and writes:
  data/events.csv  - every event with the move of every asset around it
  data/study.json  - statistics, relations and the outlook for upcoming events

Method in short (same spirit as KAT: compare event days with ordinary days,
look for persistence, check the regime before the event):
  * daily log returns per asset (yields and VIX: change in points)
  * each move is also measured in "sigmas": move / std of the previous 30 days,
    so calm and wild years can be compared
  * ordinary days = all days at least 3 days away from any Fed or CPI event
  * outlook = today's 30-day sigma x the historical event-day sigma quantiles
"""
import json
import math
import os
import re
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy import stats

RAW = 'data/raw'
OUT = 'data'
LANG = os.environ.get('RADAR_LANG', 'bg')   # 'en' writes data/study.en.json


def T(bg, en):
    """Pick the text for the language of this run."""
    return en if LANG == 'en' else bg

NY = ZoneInfo('America/New_York')

# asset key -> (file, label, kind)  kind: 'pct' (log %) or 'pts'
ASSETS = {
    'btc':    ('yh_btc_1d.csv', T('Биткойн', 'Bitcoin'), 'pct'),
    'eth':    ('yh_eth_1d.csv', T('Етериум', 'Ethereum'), 'pct'),
    'gold':   ('yh_gold_1d.csv', T('Злато', 'Gold'), 'pct'),
    'silver': ('yh_silver_1d.csv', T('Сребро', 'Silver'), 'pct'),
    'spx':    ('yh_spx_1d.csv', 'S&P 500', 'pct'),
    'eurusd': ('yh_eurusd_1d.csv', 'EUR/USD', 'pct'),
    'dxy':    ('yh_dxy_1d.csv', T('Долар (DXY)', 'Dollar (DXY)'), 'pct'),
    'oil':    ('yh_oil_1d.csv', T('Петрол', 'Oil'), 'pct'),
    'y5':     ('yh_fvx_1d.csv', T('Лихва 5г (б.т.)', '5-year rate (bp)'), 'pts100'),
    'y10':    ('yh_tnx_1d.csv', T('Лихва 10г (б.т.)', '10-year rate (bp)'), 'pts100'),
    'vix':    ('yh_vix_1d.csv', T('VIX (страх)', 'VIX (fear)'), 'pts'),
}
# Daily close time (New York) of each series. Gold and silver futures settle
# at 13:30 / 13:25, BEFORE the 14:00 Fed decision, so their Fed reaction shows
# up in the next day's close. Without this shift gold looks "calm" on Fed days.
CLOSE_ET = {'gold': '13:30', 'silver': '13:25', 'oil': '14:30'}
MAIN = ['btc', 'gold', 'spx', 'eurusd', 'eth', 'silver', 'dxy', 'y5', 'y10', 'vix', 'oil']

# Shutdowns (funding lapses) - small sample, shown case by case.
SHUTDOWNS = [
    ('2013-10-01', '2013-10-17', T('пълен, 16 дни', 'full, 16 days')),
    ('2018-01-20', '2018-01-22', T('кратък, уикенд', 'short, a weekend')),
    ('2018-12-22', '2019-01-25', T('частичен, 35 дни', 'partial, 35 days')),
    ('2025-10-01', '2025-11-12', T('пълен, 43 дни', 'full, 43 days')),
    ('2026-01-31', '2026-02-03', T('частичен, кратък', 'partial, short')),
    ('2026-02-14', '2026-04-30', T('частичен (DHS), 76 дни', 'partial (DHS), 76 days')),
]

UPCOMING = [
    {'key': 'fomc', 'date': '2026-12-09', 'at_utc': '2026-12-09T19:00:00Z', 'time_bg': T('ср, 9.12, 21:00', 'Wed 9 Dec, 21:00'),
     'title': T('Fed: решение за лихвата + прогнози', 'Fed: interest rate decision + forecasts'),
     'note': T('Пазарите залагат ~95% на повишение с 0.25% (до 4.00–4.25%). Решение, което всички очакват, само по себе си рядко мести пазара — движат го изненадите в прогнозите и пресконференцията.',
               'Markets put ~95% on a 0.25% hike (to 4.00–4.25%). A decision everyone expects rarely moves the market by itself; the surprises in the forecasts and the press conference do.'),
     'subset': 'hike'},
    {'key': 'cpi', 'date': '2026-12-10', 'at_utc': '2026-12-10T13:30:00Z', 'time_bg': T('чт, 10.12, 15:30', 'Thu 10 Dec, 15:30'),
     'title': T('Инфлация в САЩ (CPI) за ноември', 'US inflation (CPI) for November'),
     'note': T('Излиза на следващата сутрин след Fed. Златото и среброто ще отчетат двете събития заедно в затварянето на 10.12.',
               'Comes out the morning after the Fed. Gold and silver will show both events together in their 10 Dec close.'),
     'subset': None},
    {'key': 'shutdown', 'date': '2026-12-11', 'at_utc': '2026-12-12T05:01:00Z', 'time_bg': T('пт, 11.12 (краен срок), shutdown от 12.12, 07:01', 'Fri 11 Dec (deadline), shutdown from 12 Dec, 07:01'),
     'title': T('Изтича финансирането на правителството', 'US government funding runs out'),
     'note': T('Без решение на Конгреса — shutdown от събота. Случаите досега са 6 и са твърде малко за статистика: долу е обикновен ден, а отделните случаи са в таблицата.',
               'Without a decision by Congress the government shuts down from Saturday. There have been only 6 such cases, too few for statistics, so the ranges below are for an ordinary day.'),
     'subset': None},
]


# ---------------------------------------------------------------- loading
def load_close(fname):
    p = os.path.join(RAW, fname)
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p)
    col = 'Date' if 'Date' in df.columns else df.columns[0]
    s = pd.Series(pd.to_numeric(df['Close'], errors='coerce').values,
                  index=pd.to_datetime(df[col].astype(str).str[:10]))
    s = s[~s.index.duplicated(keep='last')].dropna().sort_index()
    if 'eurusd' in fname:
        # Yahoo labels the FX bar by its 00:00 UTC start, so the value under date D is
        # really the close of the previous business day (checked: with this shift the
        # daily correlation with the dollar index goes from -0.12 to -0.82).
        s.index = s.index - pd.offsets.BDay(1)
        s = s[~s.index.duplicated(keep='last')]
    return s


def returns(s, kind):
    if kind == 'pct':
        s = s[s > 0]
        r = np.log(s).diff() * 100
    elif kind == 'pts100':
        r = s.diff() * 100          # yield in % -> basis points
    else:
        r = s.diff()
    return r.dropna()


def frac(x):
    x = x.strip()
    if '-' in x:
        a, b = x.split('-', 1)
        return float(a) + frac(b)
    if '/' in x:
        a, b = x.split('/')
        return float(a) / float(b)
    return float(x)


# ---------------------------------------------------------------- events
def fomc_events():
    rows = json.load(open(os.path.join(RAW, 'fomc_statements.json'), encoding='utf-8'))
    zlb = re.compile(r'(\d[\d\-/]*|0) to (\d[\d\-/]*) percent target range for the federal funds rate', re.I)
    rng = re.compile(r'target range for the federal funds rate\s*,?\s*(?:by\s+[\d/\- ]+percentage points?\s*,?\s*)?'
                     r'(?:at|to|of)\s+(\d[\d\-/]*)\s+to\s+(\d[\d\-/]*)\s+percent', re.I)
    out = []
    for r in rows:
        txt = (r.get('text') or r.get('snippet') or '').replace('‑', '-')
        lo, hi = r.get('lo'), r.get('hi')
        if not hi:
            m = rng.search(txt) or zlb.search(txt)
            if m:
                lo, hi = m.group(1), m.group(2)
        if not hi and '2014-01-01' <= r['date'] < '2015-12-16' and 'FOMC statement' in txt:
            lo, hi = '0', '1/4'           # zero-lower-bound era: range 0-1/4 from Dec 2008 to Dec 2015
        if not hi:
            continue                      # not a rate decision (facility notices etc.)
        try:
            out.append({'date': r['date'], 'lo': frac(lo), 'hi': frac(hi), 'url': r['url']})
        except ValueError:
            continue
    out.sort(key=lambda e: e['date'])
    prev = None
    for e in out:
        d = datetime.strptime(e['date'], '%Y-%m-%d').date()
        if prev is None:
            e['kind'] = 'hold'
        elif e['hi'] > prev + 1e-9:
            e['kind'] = 'hike'
        elif e['hi'] < prev - 1e-9:
            e['kind'] = 'cut'
        else:
            e['kind'] = 'hold'
        e['change_bp'] = 0 if prev is None else round((e['hi'] - prev) * 100)
        e['sep'] = d.month in (3, 6, 9, 12)
        e['emergency'] = d.weekday() >= 5 or e['date'] in ('2020-03-03', '2020-03-15')
        # decision time: 14:00 ET (2:15 before 2013, not in range); emergency ones vary
        e['time_et'] = '17:00' if e['date'] == '2020-03-15' else ('10:00' if e['date'] == '2020-03-03' else '14:00')
        prev = e['hi']
    return out


def cpi_events():
    h = open(os.path.join(RAW, 'bls_cpi_archive.html'), encoding='utf-8', errors='ignore').read()
    pairs = re.findall(r'cpi_(\d{8})\.htm">\s*([A-Za-z]+ \d{4}) Consumer Price Index', h)
    cpi = pd.read_csv(os.path.join(RAW, 'cpi_cpi.csv'))
    core = pd.read_csv(os.path.join(RAW, 'cpi_core.csv'))
    # '-' = month not published (Oct 2025, during the shutdown)
    cpi = {m: v for m, v in zip(cpi['month'], pd.to_numeric(cpi['value'], errors='coerce')) if v == v}
    core = {m: v for m, v in zip(core['month'], pd.to_numeric(core['value'], errors='coerce')) if v == v}

    def mom(series, ym):
        y, m = map(int, ym.split('-'))
        py, pm = (y, m - 1) if m > 1 else (y - 1, 12)
        a, b = series.get(ym), series.get(f'{py}-{pm:02d}')
        return None if a is None or b is None else (a / b - 1) * 100

    def prev_ym(ym):
        y, m = map(int, ym.split('-'))
        return f'{y}-{m-1:02d}' if m > 1 else f'{y-1}-12'

    out = []
    for d8, ref in pairs:
        rel = f'{d8[4:]}-{d8[:2]}-{d8[2:4]}'
        ref_dt = datetime.strptime(ref, '%B %Y')
        ym = ref_dt.strftime('%Y-%m')
        m_now, m_prev = mom(cpi, ym), mom(cpi, prev_ym(ym))
        c_now, c_prev = mom(core, ym), mom(core, prev_ym(ym))
        e = {'date': rel, 'ref': ym, 'cpi_mom': m_now, 'core_mom': c_now, 'time_et': '08:30'}
        # Note: values are today's revised seasonally adjusted data, not first prints.
        if c_now is not None and c_prev is not None:
            e['kind'] = 'hot' if c_now > c_prev + 0.05 else ('cool' if c_now < c_prev - 0.05 else 'flat')
        else:
            e['kind'] = 'unknown'
        out.append(e)
    out.sort(key=lambda e: e['date'])
    return out


# ---------------------------------------------------------------- core study
def align(idx, d):
    """First trading day of this asset on or after date d."""
    pos = idx.searchsorted(pd.Timestamp(d))
    return pos if pos < len(idx) else None


def event_rows(R, SIG, events, etype):
    rows = []
    for e in events:
        row = {'type': etype, 'date': e['date'], 'kind': e.get('kind', '')}
        for a in MAIN:
            r = R.get(a)
            if r is None:
                continue
            p = align(r.index, e['date'])
            if p is None or p < 6 or p + 5 >= len(r):
                continue
            if (r.index[p] - pd.Timestamp(e['date'])).days > 4:
                continue
            ev_t = e.get('time_et', '00:00')
            if r.index[p] == pd.Timestamp(e['date']) and CLOSE_ET.get(a, '16:00') <= ev_t:
                p += 1                     # this close came before the event
                if p + 5 >= len(r):
                    continue
            sig = SIG[a].iloc[p]
            r0 = r.iloc[p]
            row[f'{a}_r0'] = r0
            row[f'{a}_z0'] = r0 / sig if sig and sig > 0 else np.nan
            row[f'{a}_pre5'] = r.iloc[p - 5:p].sum()
            row[f'{a}_post5'] = r.iloc[p + 1:p + 6].sum()
            row[f'{a}_post1'] = r.iloc[p + 1]
            row[f'{a}_sig'] = sig
        rows.append(row)
    return pd.DataFrame(rows)


def baseline_mask(r, event_dates, gap=3):
    ev = pd.DatetimeIndex(sorted(set(pd.Timestamp(d) for d in event_dates)))
    keep = np.ones(len(r), dtype=bool)
    for d in ev:
        lo, hi = d - pd.Timedelta(days=gap), d + pd.Timedelta(days=gap)
        keep &= ~((r.index >= lo) & (r.index <= hi))
    return keep


def q(arr, ps=(5, 25, 50, 75, 95)):
    arr = np.asarray(arr, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return None
    return [round(float(np.percentile(arr, p)), 3) for p in ps]


def summarize(df, a, base):
    """df: event rows; base: dict with baseline arrays for asset a."""
    if f'{a}_r0' not in df:
        return None
    sub = df.dropna(subset=[f'{a}_r0', f'{a}_z0'])
    n = len(sub)
    if n < 5:
        return {'n': n}
    r0, z0 = sub[f'{a}_r0'].values, sub[f'{a}_z0'].values
    absz_base = base['absz']
    big_thr = np.percentile(absz_base, 90)
    big = float(np.mean(np.abs(z0) > big_thr))
    # binomial test: is "big move" more frequent than the 10% of ordinary days?
    p_big = stats.binomtest(int(round(big * n)), n, 0.10, alternative='greater').pvalue
    up = float(np.mean(r0 > 0))
    p_up = stats.binomtest(int((r0 > 0).sum()), n, 0.5).pvalue
    # persistence: does the event-day move continue over the next 5 days?
    pr = sub[[f'{a}_r0', f'{a}_post5']].dropna()
    rho, p_rho = (stats.spearmanr(pr.iloc[:, 0], pr.iloc[:, 1]) if len(pr) >= 8 else (np.nan, np.nan))
    same = float(np.mean(np.sign(pr.iloc[:, 0]) == np.sign(pr.iloc[:, 1]))) if len(pr) else np.nan
    # pre-event drift: does the drift of the 5 days before predict the event-day move?
    dr = sub[[f'{a}_pre5', f'{a}_r0']].dropna()
    rho_pre, p_pre = (stats.spearmanr(dr.iloc[:, 0], dr.iloc[:, 1]) if len(dr) >= 8 else (np.nan, np.nan))
    # Mann-Whitney: are event-day |z| larger than ordinary days?
    p_size = stats.mannwhitneyu(np.abs(z0), absz_base, alternative='greater').pvalue
    return {
        'n': n,
        'med_abs': round(float(np.median(np.abs(r0))), 3),
        'base_med_abs': round(float(base['med_abs']), 3),
        'size_ratio': round(float(np.median(np.abs(z0)) / np.median(absz_base)), 2),
        'p_size': round(float(p_size), 4),
        'big_rate': round(big, 3),
        'p_big': round(float(p_big), 4),
        'up': round(up, 3),
        'p_up': round(float(p_up), 4),
        'q_r0': q(r0),
        'q_z0': q(z0),
        'persist_rho': None if np.isnan(rho) else round(float(rho), 3),
        'persist_p': None if np.isnan(p_rho) else round(float(p_rho), 4),
        'persist_same': None if np.isnan(same) else round(same, 3),
        'base_persist_rho': base['persist_rho'],
        'pre_rho': None if np.isnan(rho_pre) else round(float(rho_pre), 3),
        'pre_p': None if np.isnan(p_pre) else round(float(p_pre), 4),
    }


def main():
    R, SIG, LEVEL = {}, {}, {}
    for a, (f, _, kind) in ASSETS.items():
        s = load_close(f)
        if s is None or len(s) < 300:
            continue
        r = returns(s, kind)
        R[a] = r
        SIG[a] = r.rolling(30, min_periods=20).std().shift(1)
        LEVEL[a] = s

    fomc = fomc_events()
    cpi = cpi_events()
    all_dates = [e['date'] for e in fomc] + [e['date'] for e in cpi]

    BASE = {}
    for a, r in R.items():
        m = baseline_mask(r, all_dates)
        rb, sb = r[m], SIG[a][m]
        z = (rb / sb).replace([np.inf, -np.inf], np.nan).dropna()
        post5 = r.rolling(5).sum().shift(-5)
        both = pd.DataFrame({'r': r, 'p5': post5})[m].dropna()
        BASE[a] = {
            'absz': np.abs(z.values),
            'z': z.values,
            'med_abs': float(np.median(np.abs(rb.values))),
            'persist_rho': round(float(stats.spearmanr(both['r'], both['p5'])[0]), 3),
            'n': int(m.sum()),
        }

    ev_f = event_rows(R, SIG, fomc, 'fomc')
    ev_c = event_rows(R, SIG, cpi, 'cpi')
    shut = [{'date': s, 'kind': 'start', 'time_et': '00:00'} for s, _, _ in SHUTDOWNS]
    ev_s = event_rows(R, SIG, shut, 'shutdown')

    study = {'generated': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'),
             'assets': {a: {'label': ASSETS[a][1], 'kind': ASSETS[a][2]} for a in R},
             'counts': {'fomc': len(fomc), 'cpi': len(cpi), 'shutdown': len(SHUTDOWNS),
                        'fomc_first': fomc[0]['date'], 'cpi_first': cpi[0]['date']},
             'groups': {}}

    def group(name, df, label):
        g = {'label': label, 'n_events': len(df), 'assets': {}}
        for a in R:
            s = summarize(df, a, BASE[a])
            if s:
                g['assets'][a] = s
        study['groups'][name] = g

    group('fomc_all', ev_f, T('Fed — всички решения', 'Fed: all decisions'))
    group('fomc_hike', ev_f[ev_f['kind'] == 'hike'], T('Fed — повишение', 'Fed: hike'))
    group('fomc_cut', ev_f[ev_f['kind'] == 'cut'], T('Fed — понижение', 'Fed: cut'))
    group('fomc_hold', ev_f[ev_f['kind'] == 'hold'], T('Fed — без промяна', 'Fed: no change'))
    sep_dates = {e['date'] for e in fomc if e['sep']}
    group('fomc_sep', ev_f[ev_f['date'].isin(sep_dates)], T('Fed — с прогнози (мар/юни/сеп/дек)', 'Fed: with forecasts (Mar/Jun/Sep/Dec)'))
    group('fomc_recent', ev_f[ev_f['date'] >= '2022-01-01'], T('Fed — от 2022 г.', 'Fed: since 2022'))
    group('cpi_all', ev_c[ev_c['date'] >= '2014-01-01'], T('CPI — всички', 'CPI: all'))
    group('cpi_hot', ev_c[(ev_c['kind'] == 'hot') & (ev_c['date'] >= '2014-01-01')], T('CPI — ядрото се ускорява', 'CPI: core speeds up'))
    group('cpi_cool', ev_c[(ev_c['kind'] == 'cool') & (ev_c['date'] >= '2014-01-01')], T('CPI — ядрото се забавя', 'CPI: core slows down'))
    group('cpi_recent', ev_c[ev_c['date'] >= '2022-01-01'], T('CPI — от 2022 г.', 'CPI: since 2022'))

    # Cross-asset correlation on Fed and CPI days vs ordinary days (since 2018, BTC era)
    def corr_block(df):
        cols = [f'{a}_r0' for a in ['btc', 'gold', 'spx', 'eurusd', 'y5', 'dxy'] if f'{a}_r0' in df]
        sub = df[df['date'] >= '2018-01-01'][cols].dropna()
        c = sub.corr(method='spearman')
        return {'n': len(sub), 'cols': [x[:-3] for x in cols],
                'm': [[round(float(v), 2) for v in row] for row in c.values]}

    base_df = pd.DataFrame({a: R[a] for a in ['btc', 'gold', 'spx', 'eurusd', 'y5', 'dxy'] if a in R})
    base_df = base_df[base_df.index >= '2018-01-01'].dropna()
    bm = baseline_mask(base_df.iloc[:, 0], all_dates)
    cb = base_df[bm].corr(method='spearman')
    study['corr'] = {
        'fomc': corr_block(ev_f), 'cpi': corr_block(ev_c),
        'base': {'n': int(bm.sum()), 'cols': list(base_df.columns),
                 'm': [[round(float(v), 2) for v in row] for row in cb.values]},
    }

    # Regime: does calm/nervous market before the event (VIX the day before) scale the move?
    regime = {}
    if 'vix' in LEVEL:
        vix = LEVEL['vix']
        for name, df in [('fomc', ev_f), ('cpi', ev_c)]:
            regime[name] = {}
            for a in ['btc', 'gold', 'spx', 'eurusd']:
                if f'{a}_r0' not in df:
                    continue
                xs, ys = [], []
                for _, row in df.dropna(subset=[f'{a}_r0']).iterrows():
                    p = vix.index.searchsorted(pd.Timestamp(row['date'])) - 1
                    if p >= 0:
                        xs.append(vix.iloc[p])
                        ys.append(abs(row[f'{a}_r0']))
                if len(xs) >= 10:
                    rho, p = stats.spearmanr(xs, ys)
                    hi = [y for x, y in zip(xs, ys) if x >= 20]
                    lo = [y for x, y in zip(xs, ys) if x < 20]
                    regime[name][a] = {'rho': round(float(rho), 3), 'p': round(float(p), 4), 'n': len(xs),
                                       'med_abs_vix_hi': round(float(np.median(hi)), 3) if hi else None,
                                       'med_abs_vix_lo': round(float(np.median(lo)), 3) if lo else None,
                                       'n_hi': len(hi), 'n_lo': len(lo)}
    study['regime'] = regime

    # Shutdown cases, one by one
    cases = []
    for (start, end, label) in SHUTDOWNS:
        c = {'start': start, 'end': end, 'label': label, 'moves': {}}
        for a in ['btc', 'gold', 'spx', 'eurusd']:
            if a not in LEVEL:
                continue
            s = LEVEL[a]
            p0 = s.index.searchsorted(pd.Timestamp(start)) - 1
            p1 = s.index.searchsorted(pd.Timestamp(end))
            if p0 < 0 or p1 >= len(s):
                continue
            first = R[a].iloc[R[a].index.searchsorted(pd.Timestamp(start))] if R[a].index.searchsorted(pd.Timestamp(start)) < len(R[a]) else None
            c['moves'][a] = {'first_day': None if first is None else round(float(first), 2),
                             'whole': round(float((s.iloc[p1] / s.iloc[p0] - 1) * 100), 2)}
        cases.append(c)
    study['shutdowns'] = cases

    # Hourly: first hour after the event vs the next 6 hours (last ~2 years)
    study['intraday'] = intraday(fomc, cpi)

    # Outlook for the upcoming events
    now = {}
    for a in R:
        now[a] = {'sigma30': round(float(R[a].iloc[-30:].std()), 3), 'last': round(float(LEVEL[a].iloc[-1]), 4),
                  'last_date': str(LEVEL[a].index[-1].date())}
    study['now'] = now
    outlook = []
    for u in UPCOMING:
        item = dict(u)
        item['assets'] = {}
        if u['key'] == 'fomc':
            ref = study['groups']['fomc_hike' if u['subset'] == 'hike' else 'fomc_all']
            ref_all = study['groups']['fomc_all']
        elif u['key'] == 'cpi':
            ref = ref_all = study['groups']['cpi_all']
        else:
            ref = ref_all = None
        for a in ['btc', 'gold', 'spx', 'eurusd', 'eth', 'silver']:
            if a not in now:
                continue
            sig = now[a]['sigma30']
            if ref is None:
                # shutdown: ordinary-day range, shutdowns are too few for statistics
                zq = q(BASE[a]['z'])
                item['assets'][a] = {'sigma30': sig, 'range_pct': [round(sig * z, 2) for z in zq], 'basis': T('обикновен ден', 'ordinary day')}
                continue
            s_all = ref_all['assets'].get(a)
            s_sub = ref['assets'].get(a) or s_all
            if not s_all or 'q_z0' not in s_all:
                continue
            # range from the larger sample (all decisions); direction from the subset
            zq = s_all['q_z0']
            item['assets'][a] = {'sigma30': sig, 'range_pct': [round(sig * z, 2) for z in zq],
                                 'up': s_sub.get('up'), 'p_up': s_sub.get('p_up'), 'n_dir': s_sub.get('n'),
                                 'size_ratio': s_all.get('size_ratio'), 'p_size': s_all.get('p_size'),
                                 'big_rate': s_all.get('big_rate'), 'basis': ref_all['label']}
        outlook.append(item)
    study['outlook'] = outlook

    study['findings'] = findings(study)

    # Event lists for transparency
    study['fomc_list'] = [{k: e[k] for k in ('date', 'kind', 'change_bp', 'hi', 'sep')} for e in fomc]
    study['cpi_list'] = [{'date': e['date'], 'ref': e['ref'], 'kind': e['kind'],
                          'core_mom': None if e['core_mom'] is None else round(e['core_mom'], 2)} for e in cpi
                         if e['date'] >= '2014-01-01']

    os.makedirs(OUT, exist_ok=True)
    pd.concat([ev_f, ev_c, ev_s]).round(4).to_csv(os.path.join(OUT, 'events.csv'), index=False)
    study['lang'] = LANG
    with open(os.path.join(OUT, 'study.en.json' if LANG == 'en' else 'study.json'), 'w', encoding='utf-8') as f:
        json.dump(study, f, ensure_ascii=False, separators=(',', ':'), default=lambda o: None)
    print('fomc', len(fomc), 'cpi', len(cpi), 'groups', list(study['groups']))


# ---------------------------------------------------------------- findings
SHORT = {'btc': T('Биткойн', 'Bitcoin'), 'eth': T('Етериум', 'Ethereum'), 'gold': T('Златото', 'Gold'),
         'silver': T('Среброто', 'Silver'), 'spx': 'S&P 500', 'eurusd': 'EUR/USD',
         'dxy': T('Доларът (DXY)', 'The dollar (DXY)'), 'oil': T('Петролът', 'Oil'),
         'y5': T('5-год. лихва', 'The 5-year rate'), 'y10': T('10-год. лихва', 'The 10-year rate'),
         'vix': T('VIX (страхът)', 'VIX (fear)')}
EVENT_NAME = {'fomc_all': T('ден на Fed', 'a Fed day'), 'fomc_hike': T('повишение от Fed', 'a Fed hike'),
              'fomc_cut': T('понижение от Fed', 'a Fed cut'), 'fomc_hold': T('Fed без промяна', 'a Fed day with no change'),
              'fomc_sep': T('Fed с прогнози', 'a Fed day with forecasts'), 'fomc_recent': T('ден на Fed (от 2022)', 'a Fed day (since 2022)'),
              'cpi_all': T('ден на CPI', 'a CPI day'), 'cpi_hot': T('CPI с ускоряващо се ядро', 'a CPI day with core inflation speeding up'),
              'cpi_cool': T('CPI със забавящо се ядро', 'a CPI day with core inflation slowing'),
              'cpi_recent': T('ден на CPI (от 2022)', 'a CPI day (since 2022)')}


def bh(pvals):
    """Benjamini-Hochberg q-values: protects against 'found something' by pure chance
    when hundreds of tests are run at once."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank, i in enumerate(order[::-1]):
        k = n - rank
        prev = min(prev, p[i] * n / k)
        q[i] = prev
    return q


def findings(study):
    tests = []
    for g, G in study['groups'].items():
        for a, x in G['assets'].items():
            if 'p_size' not in x:
                continue
            tests.append(('size', g, a, x['p_size'], x))
            tests.append(('up', g, a, x['p_up'], x))
            if x.get('persist_p') is not None:
                tests.append(('persist', g, a, x['persist_p'], x))
            if x.get('pre_p') is not None:
                tests.append(('pre', g, a, x['pre_p'], x))
    for e, block in study.get('regime', {}).items():
        for a, x in block.items():
            tests.append(('regime', e, a, x['p'], x))
    for a, block in study.get('intraday', {}).items():
        for e, x in block.items():
            tests.append(('follow', e, a, x['p_follow'], x))
    qs = bh([t[3] for t in tests])
    out = []
    for (kind, g, a, p, x), qv in zip(tests, qs):
        x.setdefault('q', {})[kind] = round(float(qv), 4)
        if qv > 0.10:
            continue
        name = SHORT.get(a, a)
        ev = EVENT_NAME.get(g, {'fomc': T('ден на Fed', 'a Fed day'), 'cpi': T('ден на CPI', 'a CPI day')}.get(g, g))
        if kind == 'size':
            if x['size_ratio'] <= 1:
                continue
            txt = T(f"{name}: на {ev} се движи {x['size_ratio']}× повече от обикновен ден",
                    f"{name}: on {ev} it moves {x['size_ratio']}× more than on an ordinary day")
        elif kind == 'up':
            share = round(x['up'] * 100)
            txt = (T(f"{name}: на {ev} поскъпва в {share}% от случаите", f"{name}: on {ev} it rises in {share}% of cases") if x['up'] > 0.5
                   else T(f"{name}: на {ev} поевтинява в {100 - share}% от случаите", f"{name}: on {ev} it falls in {100 - share}% of cases"))
            if a in ('vix', 'y5', 'y10'):
                txt = (T(f"{name}: на {ev} се качва в {share}% от случаите", f"{name}: on {ev} it goes up in {share}% of cases") if x['up'] > 0.5
                       else T(f"{name}: на {ev} пада в {100 - share}% от случаите", f"{name}: on {ev} it goes down in {100 - share}% of cases"))
        elif kind == 'persist':
            txt = (T(f"{name}: след {ev} движението продължава следващите 5 дни", f"{name}: after {ev} the move keeps going for the next 5 days") if x['persist_rho'] > 0
                   else T(f"{name}: след {ev} движението се връща в следващите 5 дни", f"{name}: after {ev} the move reverses over the next 5 days"))
        elif kind == 'pre':
            txt = (T(f"{name}: ако е падал 5 дни преди {ev}, в деня по-често отскача", f"{name}: if it fell in the 5 days before {ev}, it more often bounces on the day") if x['pre_rho'] < 0
                   else T(f"{name}: посоката от 5-те дни преди {ev} продължава и в деня", f"{name}: the direction of the 5 days before {ev} carries on into the day"))
        elif kind == 'regime':
            if not x.get('med_abs_vix_lo'):
                continue
            k = round(x['med_abs_vix_hi'] / x['med_abs_vix_lo'], 1)
            txt = T(f"{name}: при нервен пазар (VIX ≥ 20) реакцията на {ev} е {k}× по-голяма",
                    f"{name}: in a nervous market (VIX ≥ 20) the reaction to {ev} is {k}× bigger")
        elif kind == 'follow':
            continue
        out.append({'kind': kind, 'group': g, 'asset': a, 'text': txt, 'p': p, 'q': round(float(qv), 4),
                    'n': x.get('n')})
    out.sort(key=lambda f: f['q'])
    study['n_tests'] = len(tests)
    # one line per (asset, kind, event family): the strongest version only
    seen, top = set(), []
    for f in out:
        fam = 'fomc' if f['group'].startswith('fomc') else ('cpi' if f['group'].startswith('cpi') else f['group'])
        key = (f['asset'], f['kind'], fam)
        if key in seen:
            continue
        seen.add(key)
        top.append(f)
    study['findings_top'] = top
    return out


# ---------------------------------------------------------------- hourly
def load_hourly(name):
    p = os.path.join(RAW, f'yh_{name}_1h.csv')
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p)
    idx = pd.to_datetime(df.iloc[:, 0], utc=True)
    s = pd.Series(pd.to_numeric(df['Close'], errors='coerce').values, index=idx).dropna().sort_index()
    return s[~s.index.duplicated(keep='last')]


def intraday(fomc, cpi):
    res = {}
    for name in ['btc', 'gold', 'es', 'eurusd']:
        s = load_hourly(name)
        if s is None:
            continue
        lr = np.log(s).diff() * 100
        typical = float(np.median(np.abs(lr.dropna())))
        res[name] = {}
        for etype, events in [('fomc', fomc), ('cpi', cpi)]:
            first, after, peak = [], [], []
            for e in events:
                hh, mm = map(int, e['time_et'].split(':'))
                t = datetime.strptime(e['date'], '%Y-%m-%d').replace(hour=hh, minute=0, tzinfo=NY)
                t = pd.Timestamp(t).tz_convert('UTC')
                if t < s.index[0] + pd.Timedelta(hours=3) or t > s.index[-1] - pd.Timedelta(hours=7):
                    continue
                p = s.index.searchsorted(t)           # bar that starts at/after the event hour
                if p < 1 or p + 6 >= len(s) or abs((s.index[p] - t).total_seconds()) > 3600:
                    continue
                base = s.iloc[p - 1]
                r1 = (math.log(s.iloc[p] / base)) * 100
                r6 = (math.log(s.iloc[p + 6] / s.iloc[p])) * 100
                mx = max(abs(math.log(s.iloc[p + k] / base)) * 100 for k in range(0, 7))
                first.append(r1)
                after.append(r6)
                peak.append(mx)
            if len(first) >= 6:
                first, after = np.array(first), np.array(after)
                follow = float(np.mean(np.sign(first) == np.sign(after)))
                res[name][etype] = {
                    'n': len(first), 'typical_hour': round(typical, 3),
                    'first_med_abs': round(float(np.median(np.abs(first))), 3),
                    'first_ratio': round(float(np.median(np.abs(first)) / typical), 1),
                    'peak6_med': round(float(np.median(peak)), 3),
                    'follow_share': round(follow, 3),
                    'p_follow': round(float(stats.binomtest(int(round(follow * len(first))), len(first), 0.5).pvalue), 4),
                }
    return res


if __name__ == '__main__':
    main()
