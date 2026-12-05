import os, time, json, requests, pandas as pd, yfinance as yf
from datetime import datetime
import pytz

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
IST = pytz.timezone('Asia/Kolkata')
STATE_FILE = "trade_state.json"

INDICES = {"NIFTY": ("^NSEI", 75), "BANKNIFTY": ("^NSEBANK", 30), "SENSEX": ("^BSESN", 20)}
STOCKS = {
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

def send_tg(msg, rid=None):
    if not TOKEN or not CHAT_ID: return None
    p = {"chat_id": CHAT_ID, "text": msg, "parse_mode": "HTML"}
    if rid: p["reply_to_message_id"] = rid
    try:
        r = requests.post(f"https://telegram.org{TOKEN}/sendMessage", json=p, timeout=10).json()
        return r["result"]["message_id"] if r.get("ok") else None
    except: return None

def get_oc(sym, spot, is_idx):
    if sym == "SENSEX": return {"strike": round(spot / 100) * 100, "ltp": None, "pcr": "N/A"}
    u = f"https://nseindia.com{'indices' if is_idx else 'equities'}?symbol={sym.replace('&', '%26')}"
    s = requests.Session()
    s.headers.update({"User-Agent": "Mozilla/5.0", "Referer": "https://nseindia.com"})
    try:
        s.get("https://nseindia.com", timeout=4)
        recs = s.get(u, timeout=6).json()["records"]
        exp = recs["expiryDates"][0]
        strikes = sorted({x["strikePrice"] for x in recs["data"] if x.get("expiryDate") == exp})
        st = min(strikes, key=lambda x: abs(x - spot))
        ce = sum(x["CE"]["openInterest"] for x in recs["data"] if x.get("expiryDate") == exp and "CE" in x)
        pe = sum(x["PE"]["openInterest"] for x in recs["data"] if x.get("expiryDate") == exp and "PE" in x)
        pcr = round(pe / ce, 2) if ce > 0 else 1.0
        for x in recs["data"]:
            if x.get("expiryDate") == exp and x["strikePrice"] == st and "CE" in x:
                return {"strike": st, "ltp": x["CE"]["lastPrice"], "pcr": pcr}
    except: pass
    return None

def analyze(df, is_idx):
    df = df.dropna(subset=['Close', 'High', 'Low']).copy()
    dates = sorted(set(df.index.date))
    if len(df) < 30 or len(dates) < 2: return None
    pdh = round(df[df.index.date == dates[-2]]['High'].max(), 2)
    df['EMA'] = df['Close'].ewm(span=20, adjust=False).mean()
    d = df['Close'].diff()
    rs = d.where(d > 0, 0).rolling(14).mean() / (-d.where(d < 0, 0)).rolling(14).mean()
    df['RSI'] = 100 - (100 / (1 + rs))
    m = df.index.date == dates[-1]
    tp = (df.loc[m, 'High'] + df.loc[m, 'Low'] + df.loc[m, 'Close']) / 3
    df.loc[m, 'VWAP'] = (tp * df.loc[m, 'Volume']).cumsum() / df.loc[m, 'Volume'].cumsum()
    tdf = df[m]
    if len(tdf) < 5: return None
    c, p, c1 = tdf.iloc[-2], tdf.iloc[-3], tdf.iloc[-4]
    vol_ok = True if is_idx else (c['Volume'] > 1.5 * df['Volume'].iloc[-22:-2].mean())
    rng = c['High'] - c['Low']
    body_ok = (c['Close'] > c['Open']) and (rng > 0) and ((c['Close'] - c['Open']) / rng >= 0.55)
    if (p['Close'] <= pdh) and (c['Close'] > pdh) and vol_ok and (c['Close'] > c['EMA']) and (58 <= c['RSI'] <= 76) and body_ok:
        return {"spot": round(c['Close'], 2), "pdh": pdh, "fvg": c['Low'] > c1['High']}
    return None

def main():
    today = datetime.now(IST).strftime("%Y-%m-%d")
    now = datetime.now(IST).strftime("%H:%M")
    st = {"date": today, "count": 0, "trades": {}}
    if os.path.exists(STATE_FILE):
        try:
            old = json.load(open(STATE_FILE))
            if old.get("date") == today: st = old
        except: pass

    if datetime.now(IST).weekday() >= 5 or not ("09:25" <= now <= "15:25"):
        print(f"[{now} IST] Market Closed.")
        json.dump(st, open(STATE_FILE, "w"))
        return

    for sym, tr in list(st["trades"].items()):
        if tr.get("no_ltp"): continue
        oc = get_oc(sym, tr["spot"], tr["idx"])
        time.sleep(0.8)
        if not oc or not oc["ltp"]: continue
        ltp = oc["ltp"]
        if not tr["trig"] and ltp >= tr["entry"]:
            tr["trig"] = True
            send_tg(f"✅ <b>ENTRY TRIGGERED AT {tr['entry']}</b> IN {sym} {tr['strike']} CE", tr["mid"])
        if tr["trig"] and not tr["t1_hit"] and ltp >= tr["t1"]:
            tr["t1_hit"] = True
            tr["sl"] = tr["entry"]
            send_tg(f"🎯 <b>1ST TARGET HIT: {sym} {tr['strike']} CE</b>\nLTP: {ltp} | <b>SL TRAILED TO COST ({tr['entry']}) 🔒</b>", tr["mid"])
        elif tr["trig"] and ltp >= tr["t2"]:
            send_tg(f"🔥🚀 <b>ALL TARGET HIT: {sym} {tr['strike']} CE</b>\nLTP: {ltp} | BOOK FULL PROFIT 💰", tr["mid"])
            del st["trades"][sym]
        elif tr["trig"] and ltp <= tr["sl"]:
            send_tg(f"🛑 <b>SL HIT AT {tr['sl']}</b> IN {sym} {tr['strike']} CE.", tr["mid"])
            del st["trades"][sym]

    if ("09:30" <= now <= "11:45") and (st["count"] < 4):
        tks = [v[0] for v in INDICES.values()] + [f"{k}.NS" for k in STOCKS]
        data = yf.download(tks, period="5d", interval="5m", group_by="ticker", threads=True, progress=False, auto_adjust=True)
        items = [(k, v[0], v[1], True) for k, v in INDICES.items()] + [(k, f"{k}.NS", v, False) for k, v in STOCKS.items()]
        for sym, tk, lot, is_idx in items:
            if sym in st["trades"] or st["count"] >= 4: continue
            try: res = analyze(data[tk], is_idx)
            except: res = None
            if not res: continue
            oc = get_oc(sym, res["spot"], is_idx)
            time.sleep(0.8)
            smc = " + SMC FVG ✨" if res["fvg"] else ""
            if sym == "SENSEX":
                mid = send_tg(f"🔥 <b>SENSEX PDH BREAKOUT{smc}</b>\n📌 <b>BUY SENSEX {oc['strike']} CE</b>\n📊 Spot: {res['spot']} (PDH: {res['pdh']})")
                if mid:
                    st["count"] += 1
                    st["trades"][sym] = {"no_ltp": True}
            elif oc and oc["ltp"] and oc["ltp"] > 0:
                ent = round(oc["ltp"] * 1.015, 1)
                rsk = round(ent * 0.16, 1)
                sl, t1, t2 = round(ent - rsk, 1), round(ent + rsk, 1), round(ent + rsk * 2, 1)
                mid = send_tg(f"🚨 <b>PDH BREAKOUT{smc}</b>\n📌 <b>BUY {sym} {oc['strike']} CE ABOVE {ent}</b>\n🎯 <b>TARGET:</b> {t1} / {t2}\n🛑 <b>SL:</b> {sl}\n📊 Spot: {res['spot']} (PDH: {res['pdh']}) | PCR: {oc['pcr']}")
                if mid:
                    st["count"] += 1
                    st["trades"][sym] = {"strike": oc["strike"], "entry": ent, "sl": sl, "t1": t1, "t2": t2, "lot": lot, "mid": mid, "trig": False, "t1_hit": False, "spot": res["spot"], "idx": is_idx}

    json.dump(st, open(STATE_FILE, "w"))

if __name__ == "__main__":
    main()
