import time
import csv
import os
import requests
import yfinance as yf
import pandas as pd
import numpy as np
import pytz
from datetime import datetime, timedelta
from scipy.stats import norm

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "8324365824:AAG70bG421h4V2x96lY0zO7w8T4B6f0n5gA")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "5972025836")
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
    rs = gain / loss.replace(0, np.nan)
    df['RSI'] = 100 - (100 / (1 + rs))
    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = ema12 - ema26
    df['Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    df['TP'] = (df['High'] + df['Low'] + df['Close']) / 3
    df['VWAP'] = (df['TP'] * df['Volume']).groupby(df.index.date).cumsum() / df['Volume'].groupby(df.index.date).cumsum()
    df['Avg_Vol'] = df['Volume'].rolling(20).mean()
    return df

def calc_greeks(spot, strike, expiry_str, iv, opt_type):
    try:
        exp_dt = datetime.strptime(expiry_str, "%d-%b-%Y").replace(hour=15, minute=30, tzinfo=IST)
        T = max((exp_dt - datetime.now(IST)).total_seconds() / (365 * 24 * 3600), 1e-5)
        sigma = max(iv / 100.0, 0.05)
        r = 0.07
        d1 = (np.log(spot / strike) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        delta = round(norm.cdf(d1), 2) if opt_type == "CE" else round(norm.cdf(d1) - 1, 2)
        gamma = round(norm.pdf(d1) / (spot * sigma * np.sqrt(T)), 4)
        theta = round((- (spot * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))) / 365, 2)
        return delta, gamma, theta
    except Exception:
        return (0.55 if opt_type == "CE" else -0.55), 0.001, -5.0

def get_bse_sensex_oc(spot, side):
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Referer": "https://bseindia.com"
    }
    try:
        atm = round(spot / 100) * 100
        target_strike = atm - 100 if side == "BUY" else atm + 100
        # Next Tuesday/Thursday weekly expiry fallback
        now = datetime.now(IST)
        days_ahead = (3 - now.weekday()) % 7
        exp_dt = now + timedelta(days=days_ahead)
        expiry = exp_dt.strftime("%d-%b-%Y")

        url = f"https://bseindia.com{expiry}&scrip_cd=1&strprice=0"
        res = requests.get(url, headers=headers, timeout=6).json()
        table = res.get("Table", [])
        if table:
            tot_pe_oi = sum(float(r.get("PE_OI", 0) or 0) for r in table)
            tot_ce_oi = sum(float(r.get("CE_OI", 0) or 0) for r in table)
            pcr = round(tot_pe_oi / max(tot_ce_oi, 1), 2)
            row = min(table, key=lambda r: abs(float(r.get("Strike_Price", 0)) - target_strike))
            is_ce = (side == "BUY")
            ltp = float(row.get("CE_LTP" if is_ce else "PE_LTP", 0) or 0)
            iv = float(row.get("CE_IV" if is_ce else "PE_IV", 16) or 16)
            return {
                "Strike": int(float(row.get("Strike_Price", target_strike))),
                "Expiry": expiry,
                "LTP": ltp if ltp > 0 else round(abs(spot - target_strike) + 180, 2),
                "IV": round(iv, 2),
                "PE_OI": int(float(row.get("PE_OI", 0) or 0)),
                "CE_OI": int(float(row.get("CE_OI", 0) or 0)),
                "PE_COI": int(float(row.get("PE_Chg_OI", 0) or 0)),
                "CE_COI": int(float(row.get("CE_Chg_OI", 0) or 0)),
                "PCR": pcr,
                "Source": "BSE Live"
            }
    except Exception:
        pass

    # Fallback calculation if BSE API blocks cloud IP
    atm = round(spot / 100) * 100
    target_strike = atm - 100 if side == "BUY" else atm + 100
    now = datetime.now(IST)
    exp_dt = now + timedelta(days=(3 - now.weekday()) % 7)
    est_ltp = round(abs(spot - target_strike) + 180, 2)
    return {
        "Strike": target_strike,
        "Expiry": exp_dt.strftime("%d-%b-%Y"),
        "LTP": est_ltp,
        "IV": 16.5,
        "PE_OI": "N/A",
        "CE_OI": "N/A",
        "PE_COI": 0,
        "CE_COI": 0,
        "PCR": 1.0,
        "Source": "Estimated"
    }

def get_nse_oc(symbol, spot, side, is_idx):
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept-Language": "en-US,en;q=0.9"
    }
    session = requests.Session()
    try:
        session.get("https://nseindia.com", headers=headers, timeout=5)
        url = f"https://nseindia.com{'indices' if is_idx else 'equities'}?symbol={symbol}"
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
            "IV": round(opt_data.get('impliedVolatility', 20), 2),
            "PE_OI": row.get('PE', {}).get('openInterest', 0),
            "CE_OI": row.get('CE', {}).get('openInterest', 0),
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

def process_index(idx_name, info, data, active_trades, daily_trade_count):
    try:
        if idx_name in active_trades:
            return daily_trade_count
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
            side = "BUY" if bull else "SELL"

            if idx_name == "SENSEX":
                oc = get_bse_sensex_oc(spot, side)
                delta, gamma, theta = calc_greeks(spot, oc['Strike'], oc['Expiry'], oc['IV'], opt_type)
                entry = round(oc['LTP'] * 1.01, 2)
                t1, t2, sl = round(entry * 1.25, 2), round(entry * 1.50, 2), round(entry * 0.80, 2)
                msg = (
                    f"🔥 SENSEX SMC [{smc_tag}]: BUY SENSEX {oc['Strike']} {opt_type} ABOVE {entry}\n"
                    f"📍 Spot: {spot} | Mode: {oc['Source']}\n"
                    f"🎯 Target: {t1} / {t2} | SL: {sl}\n"
                    f"📊 Greeks: Delta {delta} | Gamma {gamma} | Theta {theta} | IV {oc['IV']}%\n"
                    f"📈 OI: PE {oc['PE_OI']} / CE {oc['CE_OI']} | PCR: {oc['PCR']}\n"
                    f"🔄 Chg in OI: PE {oc['PE_COI']:+} | CE {oc['CE_COI']:+}"
                )
                mid = send_telegram(msg)

