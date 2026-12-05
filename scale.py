"""RADAR scale: long cycles, "where are we now" and optimistic/pessimistic corridors.

Same idea as the gold scale in emillion-lab/2036, but computed from data:
  * monthly averages per asset (BTC from 2014, gold from 1970, S&P 500 from 1950)
  * zigzag pivots -> cycle peaks/troughs and rise/fall phases
  * "now" = drawdown from the last high and months since it
  * analogs = past moments with a similar drawdown at a similar distance from the high;
    what happened after them gives the corridor up to 2030
Writes data/scale.json (Bulgarian) or data/scale.en.json with RADAR_LANG=en.
"""
import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

RAW = 'data/raw'
OUT = 'data'
LANG = os.environ.get('RADAR_LANG', 'bg')


def T(bg, en):
    """Pick the text for the language of this run."""
    return en if LANG == 'en' else bg


def num(v):
    """Whole number with thousands separator: 124 753 (bg) / 124,753 (en)."""
    s = f"{v:,.0f}"
    return s if LANG == 'en' else s.replace(',', ' ')


def dmy(d):
    """2025-10-06 -> 06.10.2025 (bg) / 6 Oct 2025 (en)."""
    t = pd.Timestamp(d)
    return t.strftime('%d.%m.%Y') if LANG != 'en' else f"{t.day} {t.strftime('%b %Y')}"
END = pd.Timestamp('2030-12-01')

ASSETS = {
    # zz: zigzag threshold (a reversal at least this big makes a new cycle point)
    # tol: how close the drawdown of an analog must be; start: first month used
    # an_from: analogs only from here on (BTC before 2017 was a tiny market with
    # returns that cannot repeat at today's size)
    'btc':  {'label': T('Биткойн', 'Bitcoin'), 'zz': 0.65, 'tol': 0.10, 'start': '2014-10-01', 'an_from': '2017-01-01'},
    'gold': {'label': T('Злато', 'Gold'), 'zz': 0.25, 'tol': 0.05, 'start': '1970-01-01', 'an_from': '1970-01-01'},
    'spx':  {'label': 'S&P 500', 'zz': 0.20, 'tol': 0.025, 'start': '1950-01-01', 'an_from': '1950-01-01'},
    'eth':  {'label': T('Етериум', 'Ethereum'), 'zz': 0.65, 'tol': 0.10, 'start': '2017-11-09', 'an_from': '2017-11-09'},
}

SHUTDOWNS = [('2013-10-01', '2013-10-17', 16), ('2018-01-20', '2018-01-22', 3), ('2018-12-22', '2019-01-25', 35),
             ('2025-10-01', '2025-11-12', 43), ('2026-01-31', '2026-02-03', 4), ('2026-02-14', '2026-04-30', 76)]

# Only facts that are certain; the rest of the year notes are computed from the data.
FACTS = {
    2011: [T('S&P понижава кредитния рейтинг на САЩ (август)', 'S&P downgrades the US credit rating (August)')],
    2012: [T('Халвинг на биткойн (ноември)', 'Bitcoin halving (November)')],
    2015: [T('Fed вдига лихвата за първи път от 2006 г. (декември)', 'Fed raises rates for the first time since 2006 (December)')],
    2016: [T('Халвинг на биткойн (юли)', 'Bitcoin halving (July)')],
    2020: [T('Пандемия: Fed сваля лихвата до нула (март)', 'Pandemic: the Fed cuts rates to zero (March)'), T('Халвинг на биткойн (май)', 'Bitcoin halving (May)')],
    2024: [T('САЩ одобряват борсови фондове за биткойн (януари)', 'US approves bitcoin exchange-traded funds (January)'), T('Халвинг на биткойн (април)', 'Bitcoin halving (April)')],
    2028: [T('Следващ халвинг на биткойн — очаква се около април', 'Next bitcoin halving, expected around April')],
}


def daily_close(fname):
    p = os.path.join(RAW, fname)
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p)
    s = pd.Series(pd.to_numeric(d['Close'], errors='coerce').values,
                  index=pd.to_datetime(d.iloc[:, 0].astype(str).str[:10]))
    return s[~s.index.duplicated(keep='last')].dropna().sort_index()


def monthly(asset):
    if asset == 'gold':
        m = None
        p = os.path.join(RAW, 'dh_gold_monthly.csv')
        if os.path.exists(p):
            g = pd.read_csv(p)
            m = pd.Series(g['Price'].astype(float).values, index=pd.to_datetime(g['Date'] + '-01'))
        d = daily_close('yh_gold_1d.csv')
        dm = d.resample('MS').mean() if d is not None else None
        if m is None:
            m = dm
        elif dm is not None:
            m = pd.concat([m, dm[dm.index > m.index[-1]]])   # months the dataset does not have yet
        last = d.iloc[-1] if d is not None else m.iloc[-1]
    else:
        d = daily_close('yh_spx_long_1d.csv') if asset == 'spx' else None
        if d is None:
            d = daily_close(f'yh_{asset}_1d.csv')
        m = d.resample('MS').mean()
        last = d.iloc[-1]
    m = m[m.index >= ASSETS[asset]['start']].dropna()
    return m, float(last), (d.index[-1] if d is not None else m.index[-1])


def fine(asset, m):
    """Daily closes where available (so crashes are not smoothed away), monthly before."""
    if asset == 'gold':
        d = daily_close('yh_gold_1d.csv')
        return pd.concat([m[m.index < d.index[0]], d]).sort_index()
    d = daily_close('yh_spx_long_1d.csv') if asset == 'spx' else None
    if d is None:
        d = daily_close(f'yh_{asset}_1d.csv')
    return d[d.index >= ASSETS[asset]['start']]


def zigzag(s, th):
    """Alternating peaks/troughs where the move between them is at least th (e.g. 0.25 = 25%)."""
    piv = []
    trend = 0
    hi_i = lo_i = 0
    for i in range(1, len(s)):
        v = s.iloc[i]
        if trend >= 0:
            if v > s.iloc[hi_i]:
                hi_i = i
            if v <= s.iloc[hi_i] * (1 - th):
                piv.append((hi_i, 'peak'))
                trend, lo_i = -1, i
        if trend < 0:
            if v < s.iloc[lo_i]:
                lo_i = i
            if v >= s.iloc[lo_i] * (1 + th):
                piv.append((lo_i, 'trough'))
                trend, hi_i = 1, i
    # the first pivot may be a trough reached before any confirmed peak
    return piv, trend, (hi_i if trend >= 0 else lo_i)


def analogs(f, m, tol, months_ahead, an_from):
    """Past moments with a similar drawdown at a similar distance from the high.
    f: fine (daily) series, m: monthly averages (for volatility)."""
    runmax = f.cummax()
    dd = (f / runmax - 1).values
    # days since the running high
    hi_date = f.index.to_series().where(f.values >= runmax.values - 1e-12).ffill()
    since = (f.index.to_series() - hi_date).dt.days.values
    dd0, since0 = float(dd[-1]), int(since[-1])
    cur_hi = f.index[-1] - pd.Timedelta(days=since0)
    span = max(60, since0 * 0.5)
    # monthly volatility (std of monthly log changes over the previous 36 months)
    ml = np.log(m).diff()
    vol = ml.rolling(36, min_periods=18).std()
    vol_now = float(vol.dropna().iloc[-1])
    H = len(months_ahead)
    idx = f.index
    ok = (idx >= pd.Timestamp(an_from)) & (idx < cur_hi - pd.Timedelta(days=30)) & (idx <= idx[-1] - pd.Timedelta(days=180))
    tries = [tol, tol * 1.5, tol * 2.2]
    for t in tries:
        mask = ok & (np.abs(dd - dd0) <= t) & (np.abs(since - since0) <= span)
        if dd0 > -0.02:
            mask &= dd > -0.03
        cand = np.where(mask)[0]
        eps = []
        for i in cand:
            sc = abs(dd[i] - dd0) / t + abs(since[i] - since0) / span
            if eps and (idx[i] - idx[eps[-1][-1][0]]).days <= 270:
                eps[-1].append((i, sc))
            else:
                eps.append([(i, sc)])
        picks = [min(e, key=lambda x: x[1])[0] for e in eps]
        if len(picks) >= 3 or t == tries[-1]:
            break
    out = []
    for i in picks:
        d0 = idx[i]
        v_then = vol.asof(d0)
        k_scale = 1.0 if not (v_then and v_then == v_then) else float(np.clip(vol_now / v_then, 0.33, 3.0))
        raw, adj = [1.0], [1.0]
        for k in range(1, H + 1):
            dk = d0 + pd.DateOffset(months=k)
            if dk > idx[-1]:
                raw.append(None)
                adj.append(None)
                continue
            r = float(f.asof(dk) / f.iloc[i])
            raw.append(r)
            adj.append(float(np.exp(np.log(r) * k_scale)))

        def pct(k):
            return None if k >= len(raw) or raw[k] is None else round((raw[k] - 1) * 100, 1)
        nxt = f[(idx > d0) & (idx <= d0 + pd.DateOffset(months=24))]
        worst = round((float(nxt.min()) / float(f.iloc[i]) - 1) * 100, 1) if len(nxt) else None
        out.append({'date': d0.strftime('%Y-%m-%d'), 'dd': round(float(dd[i]) * 100, 1), 'since': int(since[i]),
                    'r12': pct(12), 'r24': pct(24), 'r36': pct(36), 'worst24': worst, 'vol_scale': round(k_scale, 2),
                    'fwd': adj})
    ath = float(runmax.iloc[-1])
    return {'dd': round(dd0 * 100, 1), 'since_days': since0, 'since_months': round(since0 / 30.44, 1),
            'peak_date': cur_hi.strftime('%Y-%m-%d'), 'peak': round(ath, 2), 'tol_used': round(t * 100, 1),
            'vol_now': round(vol_now * 100, 1), 'list': out}


def corridor(an, anchor, months):
    rows = []
    for k in range(1, len(months) + 1):
        vals = [a['fwd'][k] for a in an if k < len(a['fwd']) and a['fwd'][k] is not None]
        n = len(vals)
        if n == 0:
            rows.append(None)
            continue
        v = np.array(vals)
        if n >= 5:
            p = np.percentile(v, [10, 25, 50, 75, 90])
            row = {'lo': p[0], 'pes': p[1], 'mid': p[2], 'opt': p[3], 'hi': p[4]}
        else:
            row = {'lo': v.min(), 'pes': v.min(), 'mid': float(np.median(v)), 'opt': v.max(), 'hi': v.max()}
        rows.append({'d': months[k - 1].strftime('%Y-%m'), 'n': n,
                     **{kk: round(float(vv) * anchor, 2) for kk, vv in row.items()}})
    return rows


def analog_paths(an, anchor, months):
    return [{'from': a['date'], 'path': [[months[k - 1].strftime('%Y-%m'), round(a['fwd'][k] * anchor, 2)]
                                         for k in range(1, len(months) + 1) if k < len(a['fwd']) and a['fwd'][k] is not None]}
            for a in an]


def major_peaks(f, pivots):
    """Cycle tops: zigzag peaks that were (near) a new all-time high."""
    runmax = f.cummax().values
    return [i for i, t in pivots if t == 'peak' and f.iloc[i] >= 0.95 * runmax[i]]


def past_cycles(f, pivots):
    """For each past cycle top: how deep the fall went, how long to the bottom, how long to a new high."""
    tops = major_peaks(f, pivots)
    out = []
    for i in tops:
        later = [j for j, t in pivots if t == 'trough' and j > i]
        if not later:
            continue
        # the bottom of this cycle = lowest point before the price is back above the top
        back = np.where(f.values[i + 1:] >= f.iloc[i])[0]
        end = i + 1 + back[0] if len(back) else len(f)
        j = i + int(np.argmin(f.values[i:end]))
        if f.iloc[j] / f.iloc[i] - 1 > -0.15:
            continue
        out.append({'top': f.index[i].strftime('%Y-%m-%d'), 'top_v': round(float(f.iloc[i]), 2),
                    'bottom': f.index[j].strftime('%Y-%m-%d'), 'bottom_v': round(float(f.iloc[j]), 2),
                    'depth': round((float(f.iloc[j]) / float(f.iloc[i]) - 1) * 100, 1),
                    'months_down': round((f.index[j] - f.index[i]).days / 30.44, 1),
                    'months_to_new_high': round((f.index[end] - f.index[i]).days / 30.44, 1) if end < len(f) else None})
    return out


def cycles_overlay(f, pivots, n_last=3):
    """Paths after the last few cycle tops (plus the current high), all = 1.0 at the top."""
    peaks = major_peaks(f, pivots)
    cur_hi = int(np.argmax(f.values[peaks[-1]:]) + peaks[-1]) if peaks else int(np.argmax(f.values))
    use = peaks[-n_last:]
    if cur_hi not in use and (f.iloc[cur_hi] > f.iloc[use[-1]] if use else True):
        use = (use + [cur_hi])[-(n_last + 1):]
    out = []
    for i in use:
        d0, v0 = f.index[i], float(f.iloc[i])
        path = []
        for k in range(0, 61):
            dk = d0 + pd.DateOffset(months=k)
            if dk > f.index[-1]:
                break
            path.append(round(float(f.asof(dk)) / v0, 4))
        out.append({'peak': d0.strftime('%Y-%m-%d'), 'value': round(v0, 2), 'path': path, 'current': i == use[-1]})
    return out


def fmt0(v):
    return f"{v:,.0f}".replace(',', ' ')


def at12(A, key):
    c = [x for x in A['corridor'] if x.get('n', 0) >= 2]
    return (c[11] if len(c) > 11 else (c[-1] if c else None)) and (c[11] if len(c) > 11 else c[-1])[key]


def story(a, A, study, daily):
    """Plain-language patterns and three 12-month scenarios, every number from the data."""
    N, open_ = A['now'], A['phases'][-1]
    pc = A['past_cycles'][-3:]
    pats, scen = [], []
    if pc:
        dep = [c['depth'] for c in pc]
        mon = [c['months_down'] for c in pc]
        span_m = (f"{min(mon):.0f}–{max(mon):.0f}" if round(min(mon)) != round(max(mon)) else T('около ', 'about ') + f"{min(mon):.0f}")
        d_lo, d_hi = sorted(abs(x) for x in dep)[0], sorted(abs(x) for x in dep)[-1]
        pats.append(T(f"Последните {len(pc)} вълни: спад от върха с {d_lo:.0f}% до {d_hi:.0f}%, дъното е идвало след {span_m} месеца.",
                      f"The last {len(pc)} waves fell {d_lo:.0f}% to {d_hi:.0f}% from the top; the bottom came {span_m} months later."))
    if a == 'btc':
        halv = [('2016-07-09', '2017-12-16'), ('2020-05-11', '2021-11-08'), ('2024-04-20', N['peak_date'])]
        m = [round((pd.Timestamp(p) - pd.Timestamp(h)).days / 30.44) for h, p in halv]
        pats.append(T(f"Ритъм на халвинга: върхът е идвал {m[0]}, {m[1]} и {m[2]} месеца след халвинга; "
                      "следващият халвинг е около април 2028, затова историята сочи следващ връх не преди 2029.",
                      f"Halving rhythm: the top came {m[0]}, {m[1]} and {m[2]} months after each halving. "
                      "The next halving is around April 2028, so history points to the next top no earlier than 2029."))
    if a == 'eth' and 'btc' in daily and 'eth' in daily:
        r = pd.DataFrame({'e': np.log(daily['eth']).diff(), 'b': np.log(daily['btc']).diff()}).dropna()
        x = r[r.index >= pd.Timestamp('2025-10-06')]
        beta = float(np.cov(x.e, x.b)[0, 1] / x.b.var())
        corr = float(x.corr().iloc[0, 1])
        ratio = (daily['eth'] / daily['btc']).dropna()
        r21 = float(ratio['2021-11'].mean())
        pats.append(T(f"Етериум върви с биткойн (корелация {corr:.2f}), но по-рязко: при ход на биткойн с 10% "
                      f"етериум средно се движи с {beta * 10:.0f}%.",
                      f"Ethereum moves with bitcoin (correlation {corr:.2f}) but harder: when bitcoin moves 10%, "
                      f"ethereum moves about {beta * 10:.0f}% on average."))
        chg = (ratio.iloc[-1] / r21 - 1) * 100
        pats.append(T(f"Спрямо биткойн губи от години: 1 ETH = {ratio.iloc[-1]:.4f} BTC сега срещу {r21:.4f} през ноември 2021 "
                      f"({chg:.0f}%). Новият му връх през 2025 г. едва надмина този от 2021.",
                      f"It has been losing to bitcoin for years: 1 ETH = {ratio.iloc[-1]:.4f} BTC now against {r21:.4f} in November 2021 "
                      f"({chg:.0f}%). Its new top in 2025 barely beat the one from 2021."))
    if a == 'gold':
        cb = study['corr']['base']
        i, j, k = cb['cols'].index('gold'), cb['cols'].index('dxy'), cb['cols'].index('y5')
        pats.append(T(f"Златото обикновено върви срещу долара (корелация {cb['m'][i][j]:.2f}) и срещу лихвите "
                      f"({cb['m'][i][k]:.2f}): по-силен долар и по-високи лихви го натискат.",
                      f"Gold usually moves against the dollar (correlation {cb['m'][i][j]:.2f}) and against interest rates "
                      f"({cb['m'][i][k]:.2f}): a stronger dollar and higher rates push it down."))
        g = study['groups']['fomc_all']['assets'].get('gold', {})
        if g:
            pats.append(T(f"В деня след решение на Fed златото се движи около {g['size_ratio']}× повече от обикновено.",
                          f"On the day after a Fed decision gold moves about {g['size_ratio']}× more than usual."))
    if a == 'spx':
        allc = A['past_cycles']
        md = abs(np.median([c['depth'] for c in allc]))
        mm = np.median([c['months_down'] for c in allc])
        mh = np.median([c['months_to_new_high'] for c in allc if c['months_to_new_high']])
        pats.append(T(f"От 1950 г. има {len(allc)} мечи пазара (спад над 20%); медианата им е спад с {md:.0f}% за {mm:.0f} месеца, "
                      f"а новият връх идва средно след {mh:.0f} месеца.",
                      f"Since 1950 there have been {len(allc)} bear markets (falls of more than 20%). The typical one fell {md:.0f}% over {mm:.0f} months, "
                      f"and a new top came about {mh:.0f} months after the old one."))
        tb = A['turned_bear']
        if tb['n']:
            pats.append(T(f"Сегашното отстъпление ({N['dd']:.1f}%) в {tb['k']} от {tb['n']} подобни случая е станало мечи пазар.",
                          f"A pullback like today's ({N['dd']:.1f}%) turned into a bear market in {tb['k']} of {tb['n']} similar cases."))
        rg = study['regime'].get('fomc', {}).get('spx')
        if rg and rg.get('med_abs_vix_lo'):
            x_ = rg['med_abs_vix_hi'] / rg['med_abs_vix_lo']
            pats.append(T(f"При нервен пазар (VIX над 20) реакцията на решенията на Fed е {x_:.1f}× по-голяма.",
                          f"In a nervous market (VIX above 20) the reaction to Fed decisions is {x_:.1f}× bigger."))
    # scenarios, 12 months ahead
    last = A['last']
    mid, opt, pes = at12(A, 'mid'), at12(A, 'opt'), at12(A, 'pes')
    n12 = len(A['analogs'])
    drivers = {
        'btc': (T('по-високи лихви и силен долар, принудителни продажби при сделки на заем, нови страхове за сигурността на мрежата',
                  'higher interest rates and a strong dollar, forced selling of borrowed positions, new fears about the network\'s security'),
                T('спиране на повишенията на лихвите, приток в борсовите фондове, движение към цикъла на халвинга 2028',
                  'the Fed stops raising rates, money flows into the exchange-traded funds, the run-up to the 2028 halving')),
        'eth': (T('всичко, което натиска биткойн, плюс продължаващо губене на позиции спрямо него',
                  'everything that pushes bitcoin down, plus ethereum losing more ground against it'),
                T('възстановяване на биткойн; етериум обикновено го следва по-силно и в двете посоки',
                  'bitcoin recovers; ethereum usually follows it, harder in both directions')),
        'gold': (T('по-високи реални лихви и по-силен долар; продажби след балона до януари 2026',
                   'higher real interest rates and a stronger dollar; selling after the run-up to January 2026'),
                 T('спад на лихвите, по-слаб долар, геополитически напрежения, покупки от централни банки',
                   'falling interest rates, a weaker dollar, geopolitical tension, buying by central banks')),
        'spx': (T('по-високи лихви, рецесия или спад на печалбите, продължителен shutdown',
                  'higher interest rates, a recession or falling company profits, a long government shutdown'),
                T('растящи печалби, спиране на повишенията на лихвите, спокоен пазар (VIX под 20)',
                  'growing profits, the Fed stops raising rates, a calm market (VIX below 20)')),
    }[a]
    if open_['kind'] == 'down' and pc:
        worst = min(c['depth'] for c in pc)
        medd = float(np.median([c['depth'] for c in pc]))
        lvl = N['peak'] * (1 + medd / 100)
        scen.append({'k': 'pes', 'name': T('Песимистичен', 'Pessimistic'), 'level': round(min(lvl, last), 2),
                     'text': T(f"Спадът стига медианата на миналите вълни ({medd:.0f}% от върха, най-лошо {worst:.0f}%).",
                               f"The fall reaches the typical depth of past waves ({medd:.0f}% from the top; the worst was {worst:.0f}%)."),
                     'why': drivers[0]})
    elif pes:
        scen.append({'k': 'pes', 'name': T('Песимистичен', 'Pessimistic'), 'level': pes,
                     'text': T('По-лошата четвърт от подобните моменти в миналото след 12 месеца.',
                               'Where the worse quarter of similar past moments stood 12 months later.'), 'why': drivers[0]})
    if mid:
        scen.append({'k': 'mid', 'name': T('Среден', 'Middle'), 'level': mid,
                     'text': T(f"Средното от {n12} подобни момента в миналото след 12 месеца.",
                               f"The middle of {n12} similar past moments, 12 months later."),
                     'why': T('нищо извънредно; пазарът следва обичайния си ритъм', 'nothing unusual; the market keeps its usual rhythm')})
    if opt:
        scen.append({'k': 'opt', 'name': T('Оптимистичен', 'Optimistic'), 'level': opt,
                     'text': T('По-добрата страна на подобните моменти в миналото след 12 месеца.',
                               'Where the better side of similar past moments stood 12 months later.'), 'why': drivers[1]})
    for x in scen:
        x['chg'] = round((x['level'] / last - 1) * 100, 1)
    yrs = ', '.join(x['date'][:4] for x in A['analogs'][:6]) + ('…' if n12 > 6 else '')
    basis = (T(f"Базата: {n12} подобни момента ({yrs}), дълбочината на минали вълни и нервността на пазара днес. ",
               f"Based on {n12} similar past moments ({yrs}), the depth of past waves and how nervous the market is today. ")
             + (T('Твърде малко случаи — приемай числата като посока, не като цел.', 'Too few cases: read the numbers as a direction, not a target.') if n12 < 5
                else T('Случаите са достатъчно, за да има смисъл от процентилите.', 'There are enough cases for the percentiles to mean something.')))
    return {'patterns': pats, 'scenarios': scen, 'basis': basis}


HZ = [3, 6, 12]                    # forecast horizons checked in the backtest (months)
BT_SINCE = {'spx': '1990-01-01', 'gold': '1990-01-01'}


def backtest(cfg, ser, m, since=None):
    """Run the same forecast as if it were made on the first day of each past month
    (only data before that day is used) and record where the price really ended up."""
    first = pd.Timestamp(since) if since else ser.index[0] + pd.DateOffset(years=4)
    first = max(first, pd.Timestamp(cfg['an_from']) + pd.DateOffset(years=2))
    rows = []
    for t in pd.date_range(first, ser.index[-1], freq='MS'):
        f_t, m_t = ser[ser.index < t], m[m.index < t]
        if len(f_t) < 50 or len(m_t) < 24:
            continue
        months = list(pd.date_range(m_t.index[-1] + pd.offsets.MonthBegin(1), periods=max(HZ), freq='MS'))
        try:
            an = analogs(f_t, m_t, cfg['tol'], months, cfg['an_from'])
        except (IndexError, ValueError):
            continue
        anchor = float(f_t.iloc[-1])
        corr = corridor(an['list'], anchor, months)
        row = {'d': f_t.index[-1].strftime('%Y-%m-%d'), 'v': round(anchor, 2), 'h': {}}
        for k in HZ:
            c = corr[k - 1] if k - 1 < len(corr) else None
            if not c or c['n'] < 2:
                continue
            tgt = f_t.index[-1] + pd.DateOffset(months=k)
            act = float(ser.asof(tgt)) if tgt <= ser.index[-1] else None
            row['h'][str(k)] = {**{q: c[q] for q in ('lo', 'pes', 'mid', 'opt', 'hi', 'n')},
                                'act': None if act is None else round(act, 2)}
        if row['h']:
            rows.append(row)
    return rows


def bt_summary(rows, k):
    """Share of forecasts where the real price ended inside the middle band (25-75%),
    inside the wide band (10-90%), above or below it, and whether the direction was right."""
    z = [(r['v'], r['h'][k]) for r in rows if k in r['h'] and r['h'][k]['act'] is not None]
    if not z:
        return None
    n = len(z)
    pct = lambda c: round(100 * c / n)
    return {'n': n,
            'inner': pct(sum(x['pes'] <= x['act'] <= x['opt'] for _, x in z)),
            'wide': pct(sum(x['lo'] <= x['act'] <= x['hi'] for _, x in z)),
            'above': pct(sum(x['act'] > x['hi'] for _, x in z)),
            'below': pct(sum(x['act'] < x['lo'] for _, x in z)),
            'dir': pct(sum((x['act'] > v) == (x['mid'] > v) for v, x in z))}


def snapshot(out, day):
    """Today's forecast, kept as it is, so later it can be compared with what happened.
    The first file ever written is the reference."""
    d = os.path.join(OUT, 'snapshots')
    os.makedirs(d, exist_ok=True)
    snap = {'date': day, 'assets': {}}
    for a, A in out['assets'].items():
        snap['assets'][a] = {'last': A['last'], 'last_date': A['last_date'], 'peak': A['now']['peak'], 'dd': A['now']['dd'],
                             'n': len(A['analogs']), 'corridor': A['corridor'][:24],
                             'scenarios': [{'k': x['k'], 'level': x['level']} for x in A['story']['scenarios']]}
    with open(os.path.join(d, f'{day}.json'), 'w', encoding='utf-8') as fh:
        json.dump(snap, fh, separators=(',', ':'))
    dates = sorted(f[:-5] for f in os.listdir(d) if f[:4].isdigit() and f.endswith('.json'))
    with open(os.path.join(d, 'index.json'), 'w', encoding='utf-8') as fh:
        json.dump({'reference': dates[0], 'dates': dates}, fh, separators=(',', ':'))


def year_rows(series_daily, fomc, cpi_yoy):
    years = {}
    for y in range(2010, 2027):
        row = {'year': y, 'assets': {}}
        for a, d in series_daily.items():
            sy = d[(d.index.year == y)]
            if len(sy) < 5:
                continue
            prev = d[d.index.year < y]
            start = prev.iloc[-1] if len(prev) else sy.iloc[0]
            dd = float((sy / sy.cummax() - 1).min())
            row['assets'][a] = {'chg': round(float(sy.iloc[-1] / start - 1) * 100, 1), 'end': round(float(sy.iloc[-1]), 2),
                                'maxdd': round(dd * 100, 1), 'partial': bool(y == d.index[-1].year)}
        fy = [e for e in fomc if e['date'].startswith(str(y))]
        row['fed'] = {'hikes': sum(1 for e in fy if e['kind'] == 'hike'), 'cuts': sum(1 for e in fy if e['kind'] == 'cut'),
                      'bp': sum(e['change_bp'] for e in fy), 'end': fy[-1]['hi'] if fy else (0.25 if y < 2014 else None)}
        row['cpi'] = cpi_yoy.get(y)
        row['shutdown_days'] = sum(n for s0, _, n in SHUTDOWNS if s0.startswith(str(y)))
        row['facts'] = list(FACTS.get(y, []))
        years[y] = row
    return years


def main():
    study = json.load(open(os.path.join(OUT, 'study.json'), encoding='utf-8'))
    fomc = study['fomc_list']
    # Fed upper bound by month 2010..now (0.25 until the first hike in Dec 2015)
    rate = []
    cur = 0.25
    fed_by_month = {}
    for e in fomc:
        fed_by_month.setdefault(e['date'][:7], []).append(e)
    for mth in pd.date_range('2010-01-01', pd.Timestamp.today().normalize(), freq='MS'):
        for e in fed_by_month.get(mth.strftime('%Y-%m'), []):
            cur = e['hi']
        rate.append([mth.strftime('%Y-%m'), cur])

    # CPI year-over-year in December (or latest month)
    cpi_yoy = {}
    p = os.path.join(RAW, 'cpi_cpi.csv')
    if os.path.exists(p):
        c = pd.read_csv(p)
        c['value'] = pd.to_numeric(c['value'], errors='coerce')
        c = c.dropna()
        cs = pd.Series(c['value'].values, index=pd.to_datetime(c['month'] + '-01'))
        yoy = (cs / cs.shift(12) - 1) * 100
        for y in range(2013, 2027):
            v = yoy[yoy.index.year == y].dropna()
            if len(v):
                cpi_yoy[y] = {'dec': round(float(v.iloc[-1]), 1), 'max': round(float(v.max()), 1),
                              'month': v.index[-1].strftime('%m')}

    out = {'generated': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'), 'assets': {}, 'fed_rate': rate,
           'fed_moves': [{'d': e['date'], 'k': e['kind'], 'bp': e['change_bp']} for e in fomc if e['kind'] != 'hold'],
           'shutdowns': [{'from': a, 'to': b, 'days': n} for a, b, n in SHUTDOWNS]}
    daily_for_years = {}
    series = {}
    for a, cfg in ASSETS.items():
        m, last, last_date = monthly(a)
        ser = fine(a, m)
        series[a] = (ser, m)
        piv, trend, run_i = zigzag(ser, cfg['zz'])
        # A turn that has gone at least half the threshold is shown as a provisional
        # cycle point, so a -64% bitcoin is not called "still rising" for lack of 1%.
        prov = None
        if piv:
            last_i, last_t = piv[-1]
            seg = ser.values[last_i:]
            if last_t == 'trough':
                j = last_i + int(np.argmax(seg))
                if j < len(ser) - 1 and ser.iloc[-1] <= ser.iloc[j] * (1 - cfg['zz'] / 2):
                    prov = (j, 'peak')
            else:
                j = last_i + int(np.argmin(seg))
                if j < len(ser) - 1 and ser.iloc[-1] >= ser.iloc[j] * (1 + cfg['zz'] / 2):
                    prov = (j, 'trough')
        if prov:
            piv = piv + [prov]
        months_ahead = list(pd.date_range(m.index[-1] + pd.offsets.MonthBegin(1), END, freq='MS'))
        an = analogs(ser, m, cfg['tol'], months_ahead, cfg['an_from'])
        corr = corridor(an['list'], float(ser.iloc[-1]), months_ahead)
        paths = analog_paths(an['list'], float(ser.iloc[-1]), months_ahead)
        # phases between pivots, plus the running one
        pts = [(ser.index[i], float(ser.iloc[i]), t) for i, t in piv]
        prov_d = ser.index[prov[0]] if prov else None
        phases = []
        for (d0, v0, t0), (d1, v1, t1) in zip(pts, pts[1:]):
            phases.append({'from': d0.strftime('%Y-%m-%d'), 'to': d1.strftime('%Y-%m-%d'), 'kind': 'up' if t0 == 'trough' else 'down',
                           'chg': round((v1 / v0 - 1) * 100, 1), 'months': round((d1 - d0).days / 30.44)})
        if pts:
            d0, v0, t0 = pts[-1]
            phases.append({'from': d0.strftime('%Y-%m-%d'), 'to': ser.index[-1].strftime('%Y-%m-%d'),
                           'kind': 'up' if t0 == 'trough' else 'down', 'chg': round((ser.iloc[-1] / v0 - 1) * 100, 1),
                           'months': round((ser.index[-1] - d0).days / 30.44), 'open': True,
                           'provisional': bool(prov_d is not None and d0 == prov_d)})
        hist = [[d.strftime('%Y-%m'), round(float(v), 2)] for d, v in m.items()]
        for x in an['list']:
            x.pop('fwd')
        out['assets'][a] = {
            'label': cfg['label'], 'last': round(last, 2), 'last_date': str(pd.Timestamp(last_date).date()),
            'history': hist, 'pivots': [{'d': d.strftime('%Y-%m-%d'), 'v': round(v, 2), 't': t, 'prov': bool(prov_d is not None and d == prov_d)}
                       for d, v, t in pts],
            'phases': phases, 'now': {k: v for k, v in an.items() if k != 'list'}, 'analogs': an['list'],
            'corridor': [c for c in corr if c], 'paths': paths, 'cycles': cycles_overlay(ser, piv), 'zz': cfg['zz'],
            'past_cycles': [c for c in past_cycles(ser, piv) if c['top'] < an['peak_date']],
            'turned_bear': {'n': sum(1 for x in an['list'] if x['worst24'] is not None and x['r12'] is not None),
                            'k': sum(1 for x in an['list'] if x['worst24'] is not None and x['r12'] is not None
                                     and (1 + x['worst24'] / 100) * (1 + an['dd'] / 100) <= 1 - cfg['zz'])},
            'an_from': cfg['an_from'],
        }
        dd_ = daily_close('yh_spx_1d.csv' if a == 'spx' else f'yh_{a}_1d.csv')
        if dd_ is not None:
            daily_for_years[a] = dd_
    for a, A in out['assets'].items():
        A['story'] = story(a, A, study, daily_for_years)
    years = year_rows(daily_for_years, fomc, cpi_yoy)
    # facts computed from data
    for a, A in out['assets'].items():
        for pv in A['pivots']:
            y = int(pv['d'][:4])
            if y in years and y >= 2010:
                word = T('връх', 'top') if pv['t'] == 'peak' else T('дъно', 'bottom')
                years[y]['facts'].append(T(f"{A['label']}: {word} на вълната {dmy(pv['d'])} — {num(pv['v'])}",
                                           f"{A['label']}: wave {word} on {dmy(pv['d'])} at {num(pv['v'])}"))
    for y, row in years.items():
        fd = row['fed']
        if fd['hikes'] or fd['cuts']:
            parts = []
            if fd['hikes']:
                parts.append(f"{fd['hikes']} " + (T('повишение', 'rate hike') if fd['hikes'] == 1 else T('повишения', 'rate hikes')))
            if fd['cuts']:
                parts.append(f"{fd['cuts']} " + (T('понижение', 'rate cut') if fd['cuts'] == 1 else T('понижения', 'rate cuts')))
            row['facts'].append(f"Fed: {T(' и ', ' and ').join(parts)} ({'+' if fd['bp'] > 0 else ''}{fd['bp']} {T('б.т.', 'bp')})")
        if row['shutdown_days']:
            row['facts'].append(T(f"Shutdown: {row['shutdown_days']} дни", f"Government shutdown: {row['shutdown_days']} days"))
        if row['cpi'] and row['cpi']['max'] >= 5:
            row['facts'].append(T(f"Инфлация в САЩ до {row['cpi']['max']}% годишно", f"US inflation up to {row['cpi']['max']}% a year"))
    # future years from the corridors
    future = {}
    for y in range(2027, 2031):
        row = {'year': y, 'facts': list(FACTS.get(y, [])), 'assets': {}}
        for a, A in out['assets'].items():
            c = [x for x in A['corridor'] if x['d'] == f'{y}-12'] or [x for x in A['corridor'] if x['d'].startswith(str(y))][-1:]
            if c:
                c = c[0]
                row['assets'][a] = {'pes': c['pes'], 'mid': c['mid'], 'opt': c['opt'], 'n': c['n']}
        future[y] = row
    out['years'] = {**{str(k): v for k, v in years.items()}, **{str(k): v for k, v in future.items()}}
    out['lang'] = LANG
    with open(os.path.join(OUT, 'scale.en.json' if LANG == 'en' else 'scale.json'), 'w', encoding='utf-8') as fh:
        json.dump(out, fh, ensure_ascii=False, separators=(',', ':'))
    if LANG != 'en':   # numbers only: written once, shared by both languages
        snapshot(out, datetime.now(timezone.utc).strftime('%Y-%m-%d'))
        bt = {'generated': out['generated'], 'horizons': HZ, 'assets': {}}
        for a, cfg in ASSETS.items():
            rows = backtest(cfg, *series[a], since=BT_SINCE.get(a))
            bt['assets'][a] = {'rows': rows, 'summary': {str(k): bt_summary(rows, str(k)) for k in HZ}}
        with open(os.path.join(OUT, 'backtest.json'), 'w', encoding='utf-8') as fh:
            json.dump(bt, fh, separators=(',', ':'))
        print('backtest', {a: v['summary']['12'] for a, v in bt['assets'].items()})
    for a, A in out['assets'].items():
        print(a, 'now', A['now'], 'analogs', len(A['analogs']), 'pivots', len(A['pivots']))


if __name__ == '__main__':
    main()
