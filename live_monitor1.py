#!/usr/bin/env python3
"""Live market monitor with self-scoring signals. It places no trades.

Install once:  py -m pip install pandas numpy yfinance requests
Run:           py live_monitor.py EURJPY=X --payout 0.80
Keep trading_bot.py in the same folder.

Crypto (names ending in -USD) comes from Binance, priced in USDT.
Everything else comes from Yahoo, which can be delayed.
Signals are saved to signals.csv and results to results.csv.
"""
import argparse
import csv
import os
import time
import webbrowser

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from trading_bot import rsi

LATE_LIMIT = 30        # seconds after a candle closes
ENOUGH_RESULTS = 300   # fewer results than this are too few to judge
RESULTS_FILE = "results.csv"
CURRENCIES = {"EUR", "USD", "JPY", "GBP", "AUD", "CAD", "CHF", "NZD"}


def signals(df):
    """Signal and score for every candle, each using only data up to that candle."""
    c, h, l = df["Close"], df["High"], df["Low"]
    ema9 = c.ewm(span=9, adjust=False).mean()
    ema21 = c.ewm(span=21, adjust=False).mean()
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    hist = macd - macd.ewm(span=9, adjust=False).mean()
    mid = c.rolling(20).mean()
    low14, high14 = l.rolling(14).min(), h.rolling(14).max()
    stoch = (100 * (c - low14) / (high14 - low14)).rolling(3).mean()
    r = rsi(c)
    score = (np.where(ema9 > ema21, 1, -1) + np.where(hist > 0, 1, -1)
             + np.where(c > mid, 1, -1)
             + np.where(r > 55, 1, np.where(r < 45, -1, 0))
             + np.where(stoch > stoch.shift(), 1, -1))
    rng = (h - l).rolling(14).mean()
    wild = rng > 2 * rng.rolling(200, min_periods=1).median()
    sig = np.select([wild, (score >= 4) & (r < 70), (score <= -4) & (r > 30)],
                    ["STAY OUT (too wild)", "UP", "DOWN"], "STAY OUT (no agreement)")
    return sig, score


def analyse(df):
    sig, score = signals(df)
    return str(sig[-1]), int(score[-1])


def best_hold(df, side, step, need):
    """Pick a trade length on older candles, then check it on newer ones.
    Returns (candles, wins, trades) from the newer part, or None."""
    sig = signals(df)[0]
    past = [i for i in range(200, len(df)) if sig[i] == side]
    cut = 200 + int((len(df) - 200) * 0.7)
    c, t = df["Close"].to_numpy(), df.index

    def results(h, rows):
        return [(c[i + h] > c[i]) if side == "UP" else (c[i + h] < c[i])
                for i in rows if i + h < len(df) and t[i + h] - t[i] == h * step]

    scores = {}
    for h in (1, 2, 3, 5):
        old = results(h, [i for i in past if i + h < cut])
        if len(old) >= 20:
            scores[h] = sum(old) / len(old)
    if not scores:
        return None
    h = max(scores, key=scores.get)
    new = results(h, [i for i in past if i >= cut])
    if len(new) < 10 or sum(new) / len(new) <= need:
        return None
    return h, int(sum(new)), len(new)


def is_crypto(symbol):
    return symbol.upper().endswith("-USD")


def tidy_symbol(text):
    """Accept EURJPY, EUR/JPY or EURJPY=X for a currency pair."""
    s = text.upper().replace("/", "")
    if len(s) == 6 and s[:3] in CURRENCIES and s[3:] in CURRENCIES:
        return s + "=X"
    return text.upper().replace("/", "-")


def load_record(symbols, interval):
    """Count earlier results, so restarting doesn't reset the record."""
    wins = total = 0
    if os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE, newline="") as f:
            for row in csv.reader(f):
                if len(row) == 8 and row[1] in symbols and row[2] == interval:
                    total += 1
                    wins += row[7] == "WON"
    return wins, total


def save(path, row):
    try:
        with open(path, "a", newline="") as f:
            csv.writer(f).writerow(row)
    except OSError as e:
        print(f"  Could not save to {path} (is it open in Excel?): {e}")


def binance(symbol, interval):
    rows, end = [], None
    for _ in range(2):
        q = {"symbol": symbol.upper().replace("-USD", "USDT"),
             "interval": interval, "limit": 1000}
        if end:
            q["endTime"] = end
        r = requests.get("https://data-api.binance.vision/api/v3/klines",
                         params=q, timeout=10)
        r.raise_for_status()
        chunk = r.json()
        if not chunk:
            break
        rows = chunk + rows
        end = chunk[0][0] - 1
    df = pd.DataFrame([x[:5] for x in rows], columns=["t", "Open", "High", "Low", "Close"])
    df.index = pd.to_datetime(df.pop("t"), unit="ms", utc=True)
    return df.astype(float)


def fetch(symbol, interval):
    if is_crypto(symbol):
        df = binance(symbol, interval)
    else:
        period = "5d" if interval == "1m" else "1mo"
        df = yf.Ticker(symbol).history(period=period, interval=interval)
    if df.empty:
        return df
    df = df.dropna(subset=["High", "Low", "Close"])
    now = pd.Timestamp.now(tz=df.index.tz) - pd.Timedelta("1s")
    return df[df.index + pd.Timedelta(interval) <= now]   # finished candles only


def main():
    p = argparse.ArgumentParser()
    p.add_argument("symbols", nargs="+")
    p.add_argument("--interval", default="5m", choices=["1m", "5m", "15m"])
    p.add_argument("--payout", type=float, default=0.92, help="0.80 means a win pays 80%%")
    p.add_argument("--open-chart", action="store_true")
    a = p.parse_args()
    if a.payout > 1.5:
        a.payout /= 100   # 80 was typed instead of 0.80
    if a.payout <= 0:
        p.error("payout must be above 0")

    symbols = list(dict.fromkeys(tidy_symbol(x) for x in a.symbols))
    step = pd.Timedelta(a.interval)
    need = 1 / (1 + a.payout)
    seen, next_check, pending = {}, {}, []
    wins, total = load_record(symbols, a.interval)
    print(f"Watching. You need over {need:.1%} wins to break even. Ctrl+C to stop.")
    if total:
        print(f"Saved record so far: {wins}/{total} = {wins / total:.1%}")

    while True:
        for s in symbols:
            now = pd.Timestamp.now(tz="UTC")
            if now < next_check.get(s, now):
                continue
            try:
                df = fetch(s, a.interval)
                if len(df) < 200:
                    print(f"{s}: not enough data (check the name). Retrying in 1 minute.")
                    next_check[s] = now + pd.Timedelta("60s")
                    continue
                t, price = df.index[-1], df["Close"].iloc[-1]
                if seen.get(s) == t:   # the next candle is not published yet
                    if now - t > 3 * step:
                        next_check[s] = now + pd.Timedelta("60s")
                    elif not is_crypto(s):
                        next_check[s] = now + pd.Timedelta("10s")
                    continue
                seen[s] = t
                next_check[s] = t + 2 * step

                # Score earlier signals whose time is up
                for item in pending[:]:
                    sym, due, side, entry, mins = item
                    if sym != s or t < due:
                        continue
                    pending.remove(item)
                    if due not in df.index:
                        continue   # gap in data: don't score it
                    exit_price = df.loc[due, "Close"]
                    won = exit_price > entry if side == "UP" else exit_price < entry
                    result = "WON" if won else "LOST"
                    wins += int(won)
                    total += 1
                    when = (due + step).to_pydatetime().astimezone().isoformat()
                    save(RESULTS_FILE, [when, s, a.interval, side, mins,
                                        entry, exit_price, result])
                    note = ("too few to judge" if total < ENOUGH_RESULTS
                            else f"need over {need:.1%}")
                    print(f"  {s} {side}: {result} | record {wins}/{total} "
                          f"= {wins / total:.1%} ({note})")

                age = (pd.Timestamp.now(tz=t.tz) - (t + step)).total_seconds()
                if age > 2 * step.total_seconds():
                    print(f"{s}: market closed or data delayed. Waiting for new candles.")
                    continue

                sig, score = analyse(df)
                closed = (t + step).to_pydatetime().astimezone()
                print(f"{closed:%H:%M} {s} {price:.5f}  {sig}  "
                      f"(score {score:+d}, ready {age:.0f}s after candle closed)")
                save("signals.csv", [t, s, price, sig, score])
                if sig not in ("UP", "DOWN"):
                    continue
                plan = best_hold(df, sig, step, need)
                if plan is None:
                    print("  SKIP: no trade length has held up recently")
                    continue
                hold, w, n = plan
                now = pd.Timestamp.now(tz="UTC")
                late = (now - (t + step)).total_seconds()
                if late > LATE_LIMIT:
                    print(f"  TOO LATE for this {sig} signal ({late:.0f}s old). Do not enter.")
                    continue
                end = (t + (hold + 1) * step).to_pydatetime().astimezone()
                mins = int(hold * step.total_seconds() / 60)
                print(f"\a  ENTER now ({now.to_pydatetime().astimezone():%H:%M:%S}) {sig}, "
                      f"length {mins} min, ends about {end:%H:%M}. "
                      f"Recent check: {w}/{n} won")
                pending.append((s, t + hold * step, sig, price, mins))
                if a.open_chart:
                    tv = s.replace("=X", "").replace("-", "")
                    webbrowser.open(f"https://www.tradingview.com/chart/?symbol={tv}")
            except Exception as e:
                print(f"{s}: error ({e}). Retrying in 15 seconds.")
                next_check[s] = now + pd.Timedelta("15s")
        time.sleep(2)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped.")
