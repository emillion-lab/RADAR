"""RADAR live prices: latest quote of each asset, written to data/live.json.

Small and quick on purpose: runs every 30 minutes, separate from the big daily
fetch, so the page can show today's price without re-running the analysis.
"""
import json
import os
from datetime import datetime, timezone

import yfinance as yf

TICKERS = {'btc': 'BTC-USD', 'eth': 'ETH-USD', 'gold': 'GC=F', 'spx': '^GSPC'}
OUT = os.path.join('data', 'live.json')


def main():
    out = {'generated': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'), 'assets': {}}
    for key, tk in TICKERS.items():
        try:
            d = yf.download(tk, period='5d', interval='5m', progress=False, auto_adjust=False)
            if d is None or d.empty:
                continue
            c = d['Close']
            c = (c.iloc[:, 0] if getattr(c, 'ndim', 1) > 1 else c).dropna()
            if c.empty:
                continue
            ts = c.index[-1]
            ts = ts.tz_convert('UTC') if ts.tzinfo else ts.tz_localize('UTC')
            out['assets'][key] = {'price': round(float(c.iloc[-1]), 2), 'at': ts.strftime('%Y-%m-%dT%H:%M:%SZ')}
        except Exception as e:   # one failed ticker must not stop the others
            print(key, 'failed:', e)
    if not out['assets']:
        raise SystemExit('no prices')
    with open(OUT, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, separators=(',', ':'))
    print(out)


if __name__ == '__main__':
    main()
