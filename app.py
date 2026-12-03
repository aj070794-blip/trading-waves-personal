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

# ================= 1. TELEGRAM DETAILS =================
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

# ================= 2. INDICATORS & GREEKS =================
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

# ================= 3. NSE OPTION CHAIN FETCHER =================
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

# ================= 4. SMC & TRADE LOGGER =================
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

# ================= 5. MAIN SCANNER & EXECUTION LOOP =================
indices_map = {"NIFTY": {"yf": "^NSEI", "lot": 75}, "BANKNIFTY": {"yf": "^NSEBANK", "lot": 30}, "SENSEX": {"yf": "^BSESN", "lot": 20}}
fno_lots = {
    "AXISBANK": 625, "RELIANCE": 250, "HDFCBANK": 550, "ICICIBANK": 700, "SBIN": 750, "INFY": 400, "TCS": 175, "BAJFINANCE": 125, "LT": 150, "SUNPHARMA": 350,
    "MARUTI": 50, "M&M": 350, "KOTAKBANK": 400, "BHARTIARTL": 475, "ITC": 1600, "HINDUNILVR": 300, "TATASTEEL": 5500, "ADANIENT": 300, "ADANIPORTS": 400, "NTPC": 1500,
    "POWERGRID": 1800, "ONGC": 1925, "COALINDIA": 1050, "BAJAJFINSV": 500, "TITAN": 175, "ASIANPAINT": 200, "ULTRACEMCO": 50, "HCLTECH": 350, "WIPRO": 1500, "TECHM": 600,
    "INDUSINDBK": 500, "HAL": 150, "BEL": 2850, "TRENT": 100, "ETERNAL": 2000, "JIOFIN": 2350, "DLF": 825, "BANKBARODA": 2925, "PNB": 4000, "CANBK": 6750,
    "BHEL": 2625, "TATAPOWER": 1350, "RECLTD": 1000, "PFC": 1300, "IRCTC": 875, "CHOLAFIN": 625, "DIVISLAB": 100, "CIPLA": 325, "DRREDDY": 625, "GRASIM": 250
}

active_trades = {}
daily_trade_count = 0
MAX_DAILY_TRADES = 4

send_telegram("🟢 Pro Master SMC Algo Ready! (SMC + Time Filter + Trailing SL Active)")
print("🟢 Pro Master SMC Algo Running!")

while True:
    now_str = datetime.now(IST).strftime("%H:%M")
    
    if now_str > "15:25":
        send_telegram("🔴 Market Closed (15:25 IST). Algo Stopped for Today.")
        print("Market closed. Exiting...")
        break

    if now_str < "09:45":
        print(f"[{now_str} IST] Waiting for 09:45 IST...")
        time.sleep(30)
        continue

    is_active_window = ("09:45" <= now_str <= "11:45") or ("13:15" <= now_str <= "14:45")
    
    if is_active_window and daily_trade_count < MAX_DAILY_TRADES:
        tickers = [v["yf"] for v in indices_map.values()] + [s + ".NS" for s in fno_lots.keys()]
        print(f"[{now_str} IST] Scanning {len(tickers)} symbols | Trades Today: {daily_trade_count}/{MAX_DAILY_TRADES}")
        data = yf.download(tickers, period="15d", interval="5m", group_by="ticker", threads=True, progress=False, auto_adjust=True)

        for idx_name, info in indices_map.items():
            if idx_name in active_trades or daily_trade_count >= MAX_DAILY_TRADES:
                continue
            try:
                df = add_indicators(data[info["yf"]].dropna())
                today_df = df[df.index.date == df.index.date[-1]]
                if len(today_df) < 15:
                    continue
                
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
                        daily_trade_count += 1
                    else:
                        side = "BUY" if bull else "SELL"
                        oc = get_nse_oc(idx_name, spot, side, True)
