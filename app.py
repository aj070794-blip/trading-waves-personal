import os
import time
import json
import requests
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime
import pytz

# ==========================================
# 1. कॉन्फ़िगरेशन (GitHub Secrets से लें)
# ==========================================
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

IST = pytz.timezone('Asia/Kolkata')
MAX_DAILY_TRADES = 4
STATE_FILE = "trade_state.json"

INDICES_MAP = {
    "NIFTY": {"yf": "^NSEI", "lot": 75, "step": 50},
    "BANKNIFTY": {"yf": "^NSEBANK", "lot": 30, "step": 100},
    "SENSEX": {"yf": "^BSESN", "lot": 20, "step": 100}
}

FNO_LOTS = {
    "AXISBANK": 625, "RELIANCE": 250, "HDFCBANK": 550, "ICICIBANK": 700, "SBIN": 750,
    "INFY": 400, "TCS": 175, "BAJFINANCE": 125, "LT": 150, "SUNPHARMA": 350,
    "MARUTI": 50, "M&M": 350, "KOTAKBANK": 400, "BHARTIARTL": 475, "ITC": 1600,
    "HINDUNILVR": 300, "TATASTEEL": 5500, "ADANIENT": 300, "ADANIPORTS": 400, "NTPC": 1500,
    "POWERGRID": 1800, "ONGC": 1925, "COALINDIA": 1050, "BAJAJFINSV": 500, "TITAN": 175,
    "ASIANPAINT": 200, "ULTRACEMCO": 50, "HCLTECH": 350, "WIPRO": 1500, "TECHM": 600,
    "INDUSINDBK": 500, "HAL": 150, "BEL": 2850, "TRENT": 100, "ETERNAL": 2000,
    "JIOFIN": 2350, "DLF": 825, "BANKBARODA": 2925, "PNB": 4000, "CANBK": 6750,
    "BHEL": 2625, "TATAPOWER": 1350, "RECLTD": 1000, "PFC": 1300, "IRCTC": 875,
    "CHOLAFIN": 625, "DIVISLAB": 100, "CIPLA": 325, "DRREDDY": 625, "GRASIM": 250
}

# ==========================================
# 2. स्टेट और टेलीग्राम मैनेजर
# ==========================================
def load_state():
    today_str = datetime.now(IST).strftime("%Y-%m-%d")
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                state = json.load(f)
            if state.get("date") == today_str:
                return state
        except Exception:
            pass
    return {"date": today_str, "trades_count": 0, "active_trades": {}}

def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=4)

def send_telegram(text, reply_id=None):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Missing Telegram Credentials")
        return None
    url = f"https://telegram.org{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "HTML"}
    if reply_id:
        payload["reply_to_message_id"] = reply_id
    try:
        res = requests.post(url, json=payload, timeout=10).json()
        if res.get("ok"):
            return res["result"]["message_id"]
    except Exception as e:
        print(f"Telegram Error: {e}")
    return None

# ==========================================
# 3. NSE लाइव ऑप्शन चेन डेटा
# ==========================================
def get_nse_session():
    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://nseindia.com"
    })
    try:
        session.get("https://nseindia.com", timeout=5)
    except Exception:
        pass
    return session

NSE_SESSION = get_nse_session()

def get_nse_atm_ce(symbol, spot_price, is_index=False):
    if symbol == "SENSEX":
        atm_strike = round(spot_price / 100) * 100
        return {"strike": atm_strike, "ltp": None, "pcr": "N/A"}

    url = (
        f"https://nseindia.com{symbol}"
        if is_index else
        f"https://nseindia.com{symbol.replace('&', '%26')}"
    )
    try:
        res = NSE_SESSION.get(url, timeout=6).json()
        records = res["records"]["data"]
        expiry = res["records"]["expiryDates"][0]

        strikes = sorted(list({item["strikePrice"] for item in records if item.get("expiryDate") == expiry}))
        closest_strike = min(strikes, key=lambda x: abs(x - spot_price))

        ce_oi = sum(item["CE"]["openInterest"] for item in records if item.get("expiryDate") == expiry and "CE" in item)
        pe_oi = sum(item["PE"]["openInterest"] for item in records if item.get("expiryDate") == expiry and "PE" in item)
        pcr = round(pe_oi / ce_oi, 2) if ce_oi > 0 else 1.0

        for item in records:
            if item.get("expiryDate") == expiry and item["strikePrice"] == closest_strike and "CE" in item:
                return {
                    "strike": closest_strike,
                    "ltp": item["CE"]["lastPrice"],
                    "pcr": pcr
                }
    except Exception:
        pass
    return None

# ==========================================
# 4. इंडिकेटर्स, PDH ब्रेकआउट और SMC (FVG)
# ==========================================
def add_indicators(df):
    df = df.copy()
    df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()

    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))

    today_date = df.index[-1].date()
    today_mask = df.index.date == today_date
    tp = (df.loc[today_mask, 'High'] + df.loc[today_mask, 'Low'] + df.loc[today_mask, 'Close']) / 3
    vol = df.loc[today_mask, 'Volume']
    df.loc[today_mask, 'VWAP'] = (tp * vol).cumsum() / vol.cumsum()

    return df

def check_breakout(df_full, is_index=False):
    df_full = df_full.dropna(subset=['Close', 'High', 'Low'])
    if len(df_full) < 30:
        return None

    dates = sorted(list(set(df_full.index.date)))
    if len(dates) < 2:
        return None

    today_date, prev_date = dates[-1], dates[-2]
    pdh = round(df_full[df_full.index.date == prev_date]['High'].max(), 2)

    df = add_indicators(df_full)
    today_df = df[df.index.date == today_date]
    if len(today_df) < 5:
        return None

    curr = today_df.iloc[-2]  # क्लोज हो चुकी ताजा 5-मिनट कैंडल
    prev = today_df.iloc[-3]  # पिछली कैंडल

    # 1. फ्रेश PDH ब्रेकआउट
    fresh_pdh = (prev['Close'] <= pdh) and (curr['Close'] > pdh)

    # 2. वॉल्यूम चेक (केवल स्टॉक्स के लिए)
    if is_index:
        vol_ok = True
    else:
        avg_vol = df['Volume'].iloc[-22:-2].mean()
        vol_ok = curr['Volume'] > (1.5 * avg_vol) if avg_vol > 0 else True

    # 3. ट्रेंड और RSI
    trend_ok = (curr['Close'] > curr['EMA_20']) and (pd.isna(curr['VWAP']) or curr['Close'] > curr['VWAP'])
    rsi_ok = 58 <= curr['RSI'] <= 76

    # 4. मजबूत ग्रीन कैंडल
    c_range = curr['High'] - curr['Low']
    c_body = curr['Close'] - curr['Open']
    strong_candle = (c_body > 0) and (c_range > 0) and ((c_body / c_range) >= 0.55)

    # 5. SMC Bullish FVG
    c1 = today_df.iloc[-4]
    has_fvg = curr['Low'] > c1['High']

    if fresh_pdh and vol_ok and trend_ok and rsi_ok and strong_candle:
        return {"spot": round(curr['Close'], 2), "pdh": pdh, "fvg": has_fvg}
    return None

# ==========================================
# 5. एक्टिव ट्रेड्स ट्रैकिंग (T1, T2, Trailing SL)
# ==========================================
def track_trades(state):
    for sym, tr in list(state["active_trades"].items()):
        if tr.get("no_ltp"):
            continue

        oc = get_nse_atm_ce(sym, tr["spot"], tr["is_idx"])
        time.sleep(0.8)
        if not oc or not oc["ltp"]:
            continue

        ltp = oc["ltp"]

        if not tr["trig"] and ltp >= tr["entry"]:
            tr["trig"] = True
            send_telegram(f"✅ <b>ENTRY TRIGGERED AT {tr['entry']}</b> IN {sym} {tr['strike']} CE", tr["mid"])

        if tr["trig"] and not tr["t1_hit"] and ltp >= tr["t1"]:
            tr["t1_hit"] = True
            tr["sl"] = tr["entry"]
            prof = round((ltp - tr["entry"]) * tr["lot"])
            send_telegram(
                f"🎯 <b>1ST TARGET ACHIEVED: {sym} {tr['strike']} CE</b>\n"
                f"Hit: {ltp} | Gain: ₹{prof:,}/Lot 🚀\n"
                f"<b>SL TRAILED TO COST ({tr['entry']}) 🔒</b>",
                tr["mid"]
            )
        elif tr["trig"] and ltp >= tr["t2"]:
            prof = round((ltp - tr["entry"]) * tr["lot"])
            send_telegram(
                f"🔥🚀 <b>ALL TARGET ACHIEVED: {sym} {tr['strike']} CE</b>\n"
                f"Hit: {ltp} | Total Gain: ₹{prof:,}/Lot 💰\n"
                f"BOOK FULL PROFIT & EXIT 👍",
                tr["mid"]
            )
            del state["active_trades"][sym]
        elif tr["trig"] and ltp <= tr["sl"]:
            msg = (
                f"🛡️ <b>COST-TO-COST SL HIT AT {tr['sl']}</b> IN {sym} (No Loss Exit)."
                if tr["t1_hit"] else
                f"❌ <b>SL HIT AT {tr['sl']}</b> IN {sym} {tr['strike']} CE. EXIT TRADE."
            )
            send_telegram(msg, tr["mid"])
            del state["active_trades"][sym]

# ==========================================
# 6. मुख्य रनर
# ==========================================
def main():
    state = load_state()
    now_str = datetime.now(IST).strftime("%H:%M")

    # मार्केट बंद होने पर स्टेट सेव करके बाहर आएं
    if datetime.now(IST).weekday() >= 5 or not ("09:25" <= now_str <= "15:25"):
        print(f"[{now_str} IST] Market Closed.")
        save_state(state)
        return

    if state["active_trades"]:
        track_trades(state)

    if ("09:30" <= now_str <= "11:45") and (state["trades_count"] < MAX_DAILY_TRADES):
        tickers = [v["yf"] for v in INDICES_MAP.values()] + [f"{s}.NS" for s in FNO_LOTS.keys()]
        data = yf.download(tickers, period="5d", interval="5m", group_by="ticker", threads=True, progress=False, auto_adjust=True)

        # इंडेक्स स्कैन
        for idx, info in INDICES_MAP.items():
            if idx in state["active_trades"] or state["trades_count"] >= MAX_DAILY_TRADES:
                continue
            try:
                res = check_breakout(data[info["yf"]], is_index=True)
                if res:
