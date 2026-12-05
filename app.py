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
# 1. कॉन्फ़िगरेशन और सिंबल लिस्ट
# ==========================================
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "YOUR_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "5972025836")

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
# 2. स्टेट मैनेजमेंट और टेलीग्राम अलर्ट
# ==========================================
def load_state():
    today_str = datetime.now(IST).strftime("%Y-%m-%d")
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            state = json.load(f)
        if state.get("date") == today_str:
            return state
    return {"date": today_str, "trades_count": 0, "active_trades": {}}

def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=4)

def send_telegram(text, reply_id=None):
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
# 3. NSE लाइव ऑप्शन चेन फेचर
# ==========================================
def get_nse_session():
    session = requests.Session()
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://nseindia.com"
    }
    session.headers.update(headers)
    try:
        session.get("https://nseindia.com", timeout=5)
    except Exception:
        pass
    return session

NSE_SESSION = get_nse_session()

def get_nse_atm_ce(symbol, spot_price, is_index=False):
    """NSE से ATM/1-Step OTM Call Option का लाइव LTP और Strike निकालें"""
    if symbol == "SENSEX":
        # SENSEX BSE पर ट्रेड होता है, NSE पर उपलब्ध नहीं है
        step = 100
        atm_strike = round(spot_price / step) * step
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

        # सबसे नजदीकी स्ट्राइक (ATM या थोड़ा OTM) चुनें
        strikes = sorted(list({item["strikePrice"] for item in records if item.get("expiryDate") == expiry}))
        closest_strike = min(strikes, key=lambda x: abs(x - spot_price))

        total_ce_oi = sum(item["CE"]["openInterest"] for item in records if item.get("expiryDate") == expiry and "CE" in item)
        total_pe_oi = sum(item["PE"]["openInterest"] for item in records if item.get("expiryDate") == expiry and "PE" in item)
        pcr = round(total_pe_oi / total_ce_oi, 2) if total_ce_oi > 0 else 1.0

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
# 4. इंडिकेटर्स और SMC (FVG) + PDH ब्रेकआउट
# ==========================================
def add_indicators(df):
    df = df.copy()
    df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()

    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))

    # केवल आज के डेटा पर Intraday VWAP निकालें
    today_date = df.index[-1].date()
    today_mask = df.index.date == today_date
    tp = (df.loc[today_mask, 'High'] + df.loc[today_mask, 'Low'] + df.loc[today_mask, 'Close']) / 3
    vol = df.loc[today_mask, 'Volume']
    df.loc[today_mask, 'VWAP'] = (tp * vol).cumsum() / vol.cumsum()

    return df

def check_pdh_smc_breakout(df_full, is_index=False):
    df_full = df_full.dropna(subset=['Close', 'High', 'Low'])
    if len(df_full) < 30:
        return None

    dates = sorted(list(set(df_full.index.date)))
    if len(dates) < 2:
        return None

    today_date = dates[-1]
    prev_date = dates[-2]

    # पिछले दिन का High (PDH) निकालें
    prev_day_df = df_full[df_full.index.date == prev_date]
    pdh = round(prev_day_df['High'].max(), 2)

    df = add_indicators(df_full)
    today_df = df[df.index.date == today_date]

    if len(today_df) < 5:
        return None

    curr = today_df.iloc[-2]  # क्लोज हो चुकी ताजा 5-मिनट कैंडल
    prev = today_df.iloc[-3]  # उससे पिछली कैंडल

    # 1. फ्रेश PDH ब्रेकआउट
    fresh_pdh_break = (prev['Close'] <= pdh) and (curr['Close'] > pdh)

    # 2. वॉल्यूम कन्फर्मेशन (इंडेक्स में yfinance वॉल्यूम 0 होता है, इसलिए केवल स्टॉक्स में चेक करें)
    if is_index:
        vol_ok = True
    else:
        avg_vol = df['Volume'].iloc[-22:-2].mean()
        vol_ok = curr['Volume'] > (1.5 * avg_vol) if avg_vol > 0 else True

    # 3. ट्रेंड और मोमेंटम
    trend_ok = (curr['Close'] > curr['EMA_20']) and (pd.isna(curr['VWAP']) or curr['Close'] > curr['VWAP'])
    rsi_ok = 58 <= curr['RSI'] <= 76

    # 4. मजबूत बुलिश कैंडल (बॉडी >= 55%)
    c_range = curr['High'] - curr['Low']
    c_body = curr['Close'] - curr['Open']
    strong_candle = (c_body > 0) and (c_range > 0) and ((c_body / c_range) >= 0.55)

    # 5. SMC Fair Value Gap (FVG) चेक
    c1 = today_df.iloc[-4]
    has_fvg = curr['Low'] > c1['High']

    if fresh_pdh_break and vol_ok and trend_ok and rsi_ok and strong_candle:
        return {
            "spot": round(curr['Close'], 2),
            "pdh": pdh,
            "fvg": has_fvg
        }
    return None

# ==========================================
# 5. एक्टिव ट्रेड्स ट्रैक करना (T1 Trailing SL & T2)
# ==========================================
def track_active_trades(state):
    for sym, tr in list(state["active_trades"].items()):
        if tr.get("no_ltp"):
            continue

        oc = get_nse_atm_ce(sym, tr["spot"], tr["is_idx"])
        time.sleep(0.8)
        if not oc or not oc["ltp"]:
            continue

        ltp = oc["ltp"]

        # एंट्री ट्रिगर चेक
        if not tr["trig"] and ltp >= tr["entry"]:
            tr["trig"] = True
            send_telegram(f"✅ <b>ENTRY TRIGGERED AT {tr['entry']}</b> IN {sym} {tr['strike']} CE", tr["mid"])

        # Target 1 हिट (Cost-to-Cost Trailing SL)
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

        # Target 2 हिट
        elif tr["trig"] and ltp >= tr["t2"]:
            prof = round((ltp - tr["entry"]) * tr["lot"])
            send_telegram(
                f"🔥🚀 <b>ALL TARGET ACHIEVED: {sym} {tr['strike']} CE</b>\n"
                f"Hit: {ltp} | Total Gain: ₹{prof:,}/Lot 💰\n"
                f"BOOK FULL PROFIT & EXIT 👍",
                tr["mid"]
            )
            del state["active_trades"][sym]

        # Stop-Loss हिट
        elif tr["trig"] and ltp <= tr["sl"]:
            msg = (
                f"🛡️ <b>COST-TO-COST SL HIT AT {tr['sl']}</b> IN {sym} (No Loss Exit)."
                if tr["t1_hit"] else
                f"❌ <b>SL HIT AT {tr['sl']}</b> IN {sym} {tr['strike']} CE. EXIT TRADE."
            )
            send_telegram(msg, tr["mid"])
            del state["active_trades"][sym]

# ==========================================
# 6. मुख्य स्कैनर फंक्शन
# ==========================================
def main():
    state = load_state()
    now_str = datetime.now(IST).strftime("%H:%M")

    # मार्केट टाइम चेक (09:25 AM से 03:25 PM)
    if not ("09:25" <= now_str <= "15:25"):
        print(f"[{now_str} IST] Market Closed.")
        return

    # पहले पुराने एक्टिव ट्रेड्स को अपडेट करें
    if state["active_trades"]:
        track_active_trades(state)

