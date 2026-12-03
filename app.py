import time
import csv
import os
import requests
import yfinance as yf
import pandas as pd
import numpy as np
import pytz
from datetime import datetime
from scipy.stats import norm

BOT_TOKEN = "8324365824:AAG70bG421h4V2x96lY0zO7w8T4B6f0n5gA"
CHAT_ID = "5972025836"
IST = pytz.timezone("Asia/Kolkata")
LOG_FILE = "smc_trade_log.csv"

def send_telegram(msg, reply_to=None):
    url = f"https://telegram.org{BOT_TOKEN}/sendMessage"
    payload = {"chat_id": CHAT_ID, "text": msg}
    if reply_to:
        payload["reply_to_message_id"] = reply_to
    try:
        res = requests.post(url, json=payload, timeout=10).json()
        return res.get("result", {}).get("message_id")
    except Exception:
        return None

def add_indicators(df):
    df = df.copy()
    df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['EMA_50'] = df['Close'].ewm(span=50, adjust=False).mean()
    df['EMA_200'] = df['Close'].ewm(span=200, adjust=False).mean()
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = ema12 - ema26
    df['Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    df['TP'] = (df['High'] + df['Low'] + df['Close']) / 3
    df['VWAP'] = (df['TP'] * df['Volume']).groupby(df.index.date).cumsum() / df['Volume'].groupby(df.index.date).cumsum()
    df['Avg_Vol'] = df['Volume'].rolling(20).mean()
    return df

def fast_delta(spot, strike, expiry_str, iv, opt_type):
    try:
        exp_dt = datetime.strptime(expiry_str, "%d-%b-%Y").replace(hour=15, minute=30, tzinfo=IST)
        T = max((exp_dt - datetime.now(IST)).total_seconds() / (365 * 24 * 3600), 1e-5)
        sigma = max(iv / 100.0, 0.05)
        r = 0.07
        d1 = (np.log(spot / strike) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        return round(norm.cdf(d1), 2) if opt_type == "CE" else round(norm.cdf(d1) - 1, 2)
    except Exception:
        return 0.55 if opt_type == "CE" else -0.55

def get_nse_oc(symbol, spot, side, is_idx):
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept-Language": "en-US,en;q=0.9"
    }
    session = requests.Session()
    try:
        session.get("https://nseindia.com", headers=headers, timeout=5)
        url = f"https://nseindia.com/api/option-chain-{'indices' if is_idx else 'equities'}?symbol={symbol}"
        data = session.get(url, headers=headers, timeout=8).json()
        records = data['records']['data']
        expiry = data['records']['expiryDates'][0]
        filtered = [r for r in records if r['expiryDate'] == expiry]
        tot_pe_oi = sum(r.get('PE', {}).get('openInterest', 0) for r in filtered)
        tot_ce_oi = sum(r.get('CE', {}).get('openInterest', 0) for r in filtered)
        pcr = round(tot_pe_oi / max(tot_ce_oi, 1), 2)
        strikes = sorted(list(set(r['strikePrice'] for r in filtered)))
        atm = min(strikes, key=lambda x: abs(x - spot))
        idx = strikes.index(atm)
        target_strike = strikes[max(0, idx - 1)] if side == "BUY" else strikes[min(len(strikes) - 1, idx + 1)]
        row = next(r for r in filtered if r['strikePrice'] == target_strike)
        opt_key = 'CE' if side == "BUY" else 'PE'
        opt_data = row.get(opt_key, {})
        return {
            "Strike": target_strike,
            "Expiry": expiry,
            "LTP": opt_data.get('lastPrice', 0),
            "IV": opt_data.get('impliedVolatility', 20),
            "PE_COI": row.get('PE', {}).get('changeinOpenInterest', 0),
            "CE_COI": row.get('CE', {}).get('changeinOpenInterest', 0),
            "PCR": pcr
        }
    except Exception:
        return None

def check_smc(df):
    if len(df) < 15:
        return False, False, "None"
    c1, c2, c3 = df.iloc[-3], df.iloc[-2], df.iloc[-1]
    bull_fvg = (c3['Low'] > c1['High']) and (c2['Close'] > c2['Open'])
    bear_fvg = (c3['High'] < c1['Low']) and (c2['Close'] < c2['Open'])
    prev_swing_high = df['High'].iloc[-12:-2].max()
    prev_swing_low = df['Low'].iloc[-12:-2].min()
    bull_bos = c3['Close'] > prev_swing_high
    bear_bos = c3['Close'] < prev_swing_low
    bull_sweep = (c3['Low'] < prev_swing_low) and (c3['Close'] > prev_swing_low)
    bear_sweep = (c3['High'] > prev_swing_high) and (c3['Close'] < prev_swing_high)
    bull_ob = (c2['Close'] < c2['Open']) and (c3['Close'] > c2['High']) and (c3['Close'] > c3['Open'])
    bear_ob = (c2['Close'] > c2['Open']) and (c3['Close'] < c2['Low']) and (c3['Close'] < c3['Open'])
    smc_bull = bull_fvg or bull_bos or bull_sweep or bull_ob
    smc_bear = bear_fvg or bear_bos or bear_sweep or bear_ob
    tags = []
    if bull_fvg or bear_fvg: tags.append("FVG")
    if bull_bos or bear_bos: tags.append("BOS")
    if bull_sweep or bear_sweep: tags.append("Sweep")
    if bull_ob or bear_ob: tags.append("OB")
    return smc_bull, smc_bear, "+".join(tags) if tags else "None"

def log_trade(sym, strike, opt_type, entry, exit_price, lot, status):
    file_exists = os.path.isfile(LOG_FILE)
    pnl = round((exit_price - entry) * lot)
    with open(LOG_FILE, mode="a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Date", "Symbol", "Strike", "Type", "Entry", "Exit", "PnL", "Status"])
        writer.writerow([datetime.now(IST).strftime("%Y-%m-%d %H:%M"), sym, strike, opt_type, entry, exit_price, pnl, status])
    wins, total = 0, 0
    with open(LOG_FILE, mode="r") as f:
        for row in csv.DictReader(f):
            if row["Status"] in ["T1_TRAIL_EXIT", "T2_TARGET", "SL_HIT"]:
                total += 1
                if float(row["PnL"]) > 0:
                    wins += 1
    win_rate = round((wins / total) * 100, 1) if total > 0 else 0.0
    return pnl, win_rate, total

def process_index(idx_name, info, data, active_trades, daily_trade_count):
    try:
        df = add_indicators(data[info["yf"]].dropna())
        today_df = df[df.index.date == df.index.date[-1]]
        if len(today_df) < 15:
            return daily_trade_count
        curr = today_df.iloc[-1]
        spot = round(curr['Close'], 2)
        smc_bull, smc_bear, smc_tag = check_smc(today_df)
        bull = smc_bull and (curr['Close'] > curr['VWAP']) and (curr['Close'] > curr['EMA_20'] > curr['EMA_50']) and (52 <= curr['RSI'] <= 75) and (curr['MACD'] > curr['Signal'])
        bear = smc_bear and (curr['Close'] < curr['VWAP']) and (curr['Close'] < curr['EMA_20'] < curr['EMA_50']) and (25 <= curr['RSI'] <= 48) and (curr['MACD'] < curr['Signal'])
        if bull or bear:
            opt_type = "CE" if bull else "PE"
            if idx_name == "SENSEX":
                atm = round(spot / 100) * 100
                strike = atm - 100 if bull else atm + 100
                send_telegram(f"🔥 SENSEX SMC [{smc_tag}]: BUY SENSEX {strike} {opt_type}\nSpot: {spot}")
                active_trades[idx_name] = {"done": True}
                return daily_trade_count + 1
            side = "BUY" if bull else "SELL"
            oc = get_nse_oc(idx_name, spot, side, True)
            time.sleep(1)
            if oc and oc['LTP'] > 0:
                entry = round(oc['LTP'] * 1.01, 2)
                t1, t2, sl = round(entry * 1.25, 2), round(entry * 1.50, 2), round(entry * 0.80, 2)
                mid = send_telegram(f"🔥 INDEX SMC [{smc_tag}]: BUY {idx_name} {oc['Strike']} {opt_type} ABOVE {entry}\nTARGET :- {t1} / {t2}\nSL :- {sl}\nPCR: {oc['PCR']}")
                active_trades[idx_name] = {"strike": oc['Strike'], "type": opt_type, "entry": entry, "t1": t1, "t2": t2, "sl": sl, "lot": info['lot'], "mid": mid, "trig": False, "t1_hit": False, "spot": spot, "is_idx": True}
                return daily_trade_count + 1
    except Exception:
        pass
    return daily_trade_count

def process_stock(sym, lot_sz, data, active_trades, daily_trade_count):
    try:
        df = add_indicators(data[sym + ".NS"].dropna())
        today_df = df[df.index.date == df.index.date[-1]]
        if len(today_df) < 15:
            return daily_trade_count
        curr = today_df.iloc[-1]
        spot = round(curr['Close'], 2)
        hvol = curr['Volume'] > (1.2 * curr['Avg_Vol'])
        smc_bull, smc_bear, smc_tag = check_smc(today_df)
        bull = smc_bull and hvol and (curr['Close'] > curr['VWAP']) and (curr['Close'] > curr['Open']) and (curr['Close'] > curr['EMA_20'] > curr['EMA_50']) and (52 <= curr['RSI'] <= 75) and (curr['MACD'] > curr['Signal'])
        bear = smc_bear and hvol and (curr['Close'] < curr['VWAP']) and (curr['Close'] < curr['Open']) and (curr['Close'] < curr['EMA_20'] < curr['EMA_50']) and (25 <= curr['RSI'] <= 48) and (curr['MACD'] < curr['Signal'])
        if bull or bear:
            opt_type = "CE" if bull else "PE"
            side = "BUY" if bull else "SELL"
            oc = get_nse_oc(sym, spot, side, False)
            time.sleep(1)
            if oc and oc['LTP'] > 0:
                oi_ok = (oc['PE_COI'] > oc['CE_COI'] and oc['PCR'] >= 0.8) if bull else (oc['CE_COI'] > oc['PE_COI'] and oc['PCR'] <= 0.8)
                delta = fast_delta(spot, oc['Strike'], oc['Expiry'], oc['IV'], opt_type)
                if oi_ok and ((delta >= 0.50) if bull else (delta <= -0.50)):
                    entry = round(oc['LTP'] * 1.01, 2)
                    t1, t2, sl = round(entry * 1.25, 2), round(entry * 1.50, 2), round(entry * 0.80, 2)
                    be = round(oc['Strike'] + entry, 2) if bull else round(oc['Strike'] - entry, 2)
                    mid = send_telegram(f"⚡ STOCK SMC [{smc_tag}]: BUY {sym} {oc['Strike']} {opt_type} ABOVE {entry}\nTARGET :- {t1} / {t2}\nSL :- {sl}\nBreakeven: {be} | Delta: {delta} | PCR: {oc['PCR']}")
