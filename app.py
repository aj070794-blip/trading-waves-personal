import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import norm
from SmartApi import SmartConnect
import pyotp
from datetime import datetime, timedelta
from streamlit_autorefresh import st_autorefresh

st.set_page_config(page_title="THE TRADING WAVES - 100% Auto Buy/Sell/Target", layout="wide")

# --- BLACK-SCHOLES GREEKS ---
def calculate_greeks(S, K, T, r, sigma, option_type="CE"):
    if T <= 0 or sigma <= 0:
        return {"Delta": 0.0, "Theta": 0.0, "Gamma": 0.0, "Vega": 0.0}
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
    vega = S * norm.pdf(d1) * np.sqrt(T) / 100
    if option_type == "CE":
        delta = norm.cdf(d1)
        theta = (- (S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
    else:
        delta = norm.cdf(d1) - 1
        theta = (- (S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T)) + r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
    return {"Delta": round(delta, 2), "Theta": round(theta, 2), "Gamma": round(gamma, 4), "Vega": round(vega, 2)}

# --- AUTO SMC, VWAP & EMA ENGINE ---
def analyze_candles(df):
    df["EMA21"] = df["close"].ewm(span=21, adjust=False).mean()
    df["EMA50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["EMA200"] = df["close"].ewm(span=200, adjust=False).mean()
    
    tp = (df["high"] + df["low"] + df["close"]) / 3
    df["VWAP"] = (tp * df["volume"]).cumsum() / df["volume"].cumsum()
    
    # SMC Structure (Last 20 candles Break of Structure)
    recent_high = df["high"].iloc[-20:-1].max()
    recent_low = df["low"].iloc[-20:-1].min()
    last_close = df["close"].iloc[-1]
    prev_close = df["close"].iloc[-2]
    
    if last_close > recent_high:
        smc = "Bullish BOS"
        ob_entry = round(df["low"].iloc[-3:-1].min(), 2)
        ob_sl = round(recent_low, 2)
    elif last_close < recent_low:
        smc = "Bearish BOS"
        ob_entry = round(df["high"].iloc[-3:-1].max(), 2)
        ob_sl = round(recent_high, 2)
    else:
        smc = "Sideways / Range"
        ob_entry = last_close
        ob_sl = recent_low
        
    return {
        "spot": last_close,
        "prev_close": prev_close,
        "vwap": round(df["VWAP"].iloc[-1], 2),
        "ema21": round(df["EMA21"].iloc[-1], 2),
        "ema50": round(df["EMA50"].iloc[-1], 2),
        "ema200": round(df["EMA200"].iloc[-1], 2),
        "smc": smc,
        "entry": ob_entry,
        "sl": ob_sl
    }

st.title("THE TRADING WAVES • 100% Auto Buy / Sell / Target")
st.caption("Fully Automated Angel One SmartAPI Engine • Zero Manual Typing")

with st.sidebar:
    st.header("1. 1-Minute Auto Timer")
    auto_mode = st.toggle("Start 100% Auto Mode", value=False)
    if auto_mode:
        count = st_autorefresh(interval=60000, limit=500, key="full_auto_timer")
        st.success(f"Auto Engine Running (Scan #{count})")

    st.header("2. Angel One SmartAPI Login")
    api_key = st.text_input("SmartAPI Key", type="password")
    client_id = st.text_input("Client ID")
    pin = st.text_input("4-Digit MPIN", type="password")
    totp_secret = st.text_input("TOTP Secret Key", type="password")
    
    st.header("3. Index & Expiry")
    symbol_name = st.selectbox("Select Index", ["NIFTY", "BANKNIFTY"])
    token_map = {"NIFTY": "99926000", "BANKNIFTY": "99926009"}
    step_map = {"NIFTY": 50, "BANKNIFTY": 100}
    days_to_expiry = st.number_input("Days to Expiry", min_value=0, max_value=30, value=3)
    expiry_str = st.text_input("Current Expiry Date (e.g. 04DEC2026)", "04DEC2026").upper()

if auto_mode or st.button("Scan Live Market Now", use_container_width=True):
    if not (api_key and client_id and pin and totp_secret):
        st.error("Sidebar mein apna Angel One SmartAPI Key, Client ID, MPIN aur TOTP Secret dalein.")
        st.stop()
        
    try:
        # 1. Auto Login / Session Reuse
        if "smart_session" not in st.session_state:
            smartApi = SmartConnect(api_key=api_key)
            totp = pyotp.TOTP(totp_secret).now()
            session = smartApi.generateSession(client_id, pin, totp)
            if not session["status"]:
                st.error(f"Login Failed: {session['message']}")
                st.stop()
            st.session_state["smart_session"] = smartApi
        else:
            smartApi = st.session_state["smart_session"]
            
        # 2. Fetch Live 5-Min Candles
        to_date = datetime.now().strftime("%Y-%m-%d %H:%M")
        from_date = (datetime.now() - timedelta(days=5)).strftime("%Y-%m-%d %H:%M")
        historicParam = {
            "exchange": "NSE",
            "symboltoken": token_map[symbol_name],
            "interval": "FIVE_MINUTE",
            "fromdate": from_date,
            "todate": to_date
        }
        candle_res = smartApi.getCandleData(historicParam)
        df = pd.DataFrame(candle_res["data"], columns=["timestamp", "open", "high", "low", "close", "volume"])
        
        # 3. Calculate All Technicals & SMC Automatically
        tech = analyze_candles(df)
        spot = tech["spot"]
        step = step_map[symbol_name]
        atm = round(spot / step) * step
        
        # 4. Auto Fetch Live Option Greeks & OI from Angel One
        try:
            greek_res = smartApi.optionGreek({"name": symbol_name, "expirydate": expiry_str})
            ce_chg_oi, pe_chg_oi, iv_val, ce_ltp, pe_ltp = 0, 0, 14.5, 140.0, 140.0
            if greek_res and greek_res.get("status"):
                for item in greek_res.get("data", []):
                    if float(item.get("strikePrice", 0)) == float(atm):
                        if item.get("optionType") == "CE":
                            iv_val = float(item.get("impliedVolatility", 14.5))
                        elif item.get("optionType") == "PE":
                            iv_val = float(item.get("impliedVolatility", 14.5))
        except Exception:
            iv_val = 14.5

        # 5. Price Action & Momentum Momentum-OI Proxy (Auto Detected)
        price_up = spot > tech["prev_close"]
        vol_rising = df["volume"].iloc[-1] > df["volume"].iloc[-5:-1].mean()
        
        if price_up and vol_rising:
            oi_signal = "Long Buildup / Strong Bullish Momentum"
        elif price_up and not vol_rising:
            oi_signal = "Short Covering (Bullish)"
        elif not price_up and vol_rising:
            oi_signal = "Short Buildup / Strong Bearish Momentum"
        else:
            oi_signal = "Long Unwinding (Bearish)"

        st.divider()
        st.caption(f"Auto Scan Time: {datetime.now().strftime('%I:%M:%S %p')}")
        
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Live Spot", f"{spot}")
        m2.metric("VWAP | EMA 21", f"{tech['vwap']} | {tech['ema21']}")
        m3.metric("EMA 50 | 200", f"{tech['ema50']} | {tech['ema200']}")
        m4.metric("Auto SMC", tech["smc"])
        st.info(f"**Auto Buildup Status:** {oi_signal}")

        T = max(days_to_expiry, 0.5) / 365.0
        bullish_all = (tech["smc"] == "Bullish BOS") and (spot > tech["vwap"]) and (spot > tech["ema21"] > tech["ema50"])
        bearish_all = (tech["smc"] == "Bearish BOS") and (spot < tech["vwap"]) and (spot < tech["ema21"] < tech["ema50"])

        if bullish_all:
            strike = atm - step  # ITM Call
            greeks = calculate_greeks(spot, strike, T, 0.07, iv_val/100, "CE")
            risk = max(10.0, abs(tech["entry"] - tech["sl"]))
            t1_spot = round(tech["entry"] + (risk * 2), 1)
            t2_spot = round(tech["entry"] + (risk * 3), 1)
            
            est_ltp = round(abs(spot - strike) + (iv_val * 4), 1)
            opt_sl = round(max(5.0, est_ltp - (risk * abs(greeks["Delta"]))), 1)
            opt_t1 = round(est_ltp + (risk * 2 * abs(greeks["Delta"])), 1)
            opt_t2 = round(est_ltp + (risk * 3 * abs(greeks["Delta"])), 1)

            st.success(f"AUTO BUY SIGNAL: {symbol_name} {strike} CE (Call)")
            
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Spot Entry", f"{tech['entry']}")
            s2.metric("Spot Stop Loss", f"{tech['sl']}")
            s3.metric("Spot Target 1 (1:2)", f"{t1_spot}")
            s4.metric("Spot Target 2 (1:3)", f"{t2_spot}")

            o1, o2, o3, o4 = st.columns(4)
            o1.metric("Est. Option Entry", f"₹{est_ltp}")
            o2.metric("Option Stop Loss", f"₹{opt_sl}")
            o3.metric("Option Target 1", f"₹{opt_t1}")
            o4.metric("Option Target 2", f"₹{opt_t2}")

        elif bearish_all:
            strike = atm + step  # ITM Put
            greeks = calculate_greeks(spot, strike, T, 0.07, iv_val/100, "PE")
            risk = max(10.0, abs(tech["sl"] - tech["entry"]))
            t1_spot = round(tech["entry"] - (risk * 2), 1)
            t2_spot = round(tech["entry"] - (risk * 3), 1)
            
            est_ltp = round(abs(strike - spot) + (iv_val * 4), 1)
            opt_sl = round(max(5.0, est_ltp - (risk * abs(greeks["Delta"]))), 1)
            opt_t1 = round(est_ltp + (risk * 2 * abs(greeks["Delta"])), 1)
            opt_t2 = round(est_ltp + (risk * 3 * abs(greeks["Delta"])), 1)

            st.error(f"AUTO SELL / PUT SIGNAL: {symbol_name} {strike} PE (Put)")
            
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Spot Entry", f"{tech['entry']}")
            s2.metric("Spot Stop Loss", f"{tech['sl']}")
            s3.metric("Spot Target 1 (1:2)", f"{t1_spot}")
            s4.metric("Spot Target 2 (1:3)", f"{t2_spot}")

            o1, o2, o3, o4 = st.columns(4)
            o1.metric("Est. Option Entry", f"₹{est_ltp}")
            o2.metric("Option Stop Loss", f"₹{opt_sl}")
            o3.metric("Option Target 1", f"₹{opt_t1}")
            o4.metric("Option Target 2", f"₹{opt_t2}")

        else:
            st.warning("WAITING FOR SETUP: Market abhi SMC + VWAP + EMA (21/50/200) confluence mein nahi hai.")

