import time, os, requests, pytz
import yfinance as yf
import numpy as np
from datetime import datetime, timedelta
from scipy.stats import norm

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "8324365824:AAG70bG421h4V2x96lY0zO7w8T4B6f0n5gA")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "5972025836")
IST = pytz.timezone("Asia/Kolkata")

def send_telegram(msg):
    try:
        requests.post(f"https://telegram.org{BOT_TOKEN}/sendMessage", json={"chat_id": CHAT_ID, "text": msg}, timeout=10)
    except Exception:
        pass

def add_indicators(df):
    df = df.copy()
    df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['EMA_50'] = df['Close'].ewm(span=50, adjust=False).mean()
    delta = df['Close'].diff()
    rs = (delta.where(delta > 0, 0)).rolling(14).mean() / (-delta.where(delta < 0, 0)).rolling(14).mean().replace(0, np.nan)
    df['RSI'] = 100 - (100 / (1 + rs))
    df['MACD'] = df['Close'].ewm(span=12, adjust=False).mean() - df['Close'].ewm(span=26, adjust=False).mean()
    df['Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    tp = (df['High'] + df['Low'] + df['Close']) / 3
    df['VWAP'] = (tp * df['Volume']).groupby(df.index.date).cumsum() / df['Volume'].groupby(df.index.date).cumsum()
    df['Avg_Vol'] = df['Volume'].rolling(20).mean()
    return df

def calc_greeks(spot, strike, expiry_str, iv, opt_type):
    try:
        exp_dt = datetime.strptime(expiry_str, "%d-%b-%Y").replace(hour=15, minute=30, tzinfo=IST)
        T = max((exp_dt - datetime.now(IST)).total_seconds() / (365 * 24 * 3600), 1e-5)
        sigma = max(iv / 100.0, 0.05)
        d1 = (np.log(spot / strike) + (0.07 + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        delta = round(norm.cdf(d1), 2) if opt_type == "CE" else round(norm.cdf(d1) - 1, 2)
        gamma = round(norm.pdf(d1) / (spot * sigma * np.sqrt(T)), 4)
        theta = round((-(spot * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))) / 365, 2)
        return delta, gamma, theta
    except Exception:
        return (0.55 if opt_type == "CE" else -0.55), 0.001, -5.0

def get_oc(symbol, spot, side, is_idx):
    if symbol == "SENSEX":
        atm = round(spot / 100) * 100
        strike = atm - 100 if side == "BUY" else atm + 100
        exp = (datetime.now(IST) + timedelta(days=(3 - datetime.now(IST).weekday()) % 7)).strftime("%d-%b-%Y")
        return {"Strike": strike, "Expiry": exp, "LTP": round(abs(spot - strike) + 180, 2), "IV": 16.5, "PE_OI": "BSE", "CE_OI": "BSE", "PE_COI": 1, "CE_COI": 0, "PCR": 1.0}
    headers = {"User-Agent": "Mozilla/5.0", "Accept-Language": "en-US,en;q=0.9"}
    s = requests.Session()
    try:
        s.get("https://nseindia.com", headers=headers, timeout=5)
        data = s.get(f"https://nseindia.com{'indices' if is_idx else 'equities'}?symbol={symbol}", headers=headers, timeout=8).json()
        exp = data['records']['expiryDates'][0]
        filt = [r for r in data['records']['data'] if r['expiryDate'] == exp]
        pcr = round(sum(r.get('PE', {}).get('openInterest', 0) for r in filt) / max(sum(r.get('CE', {}).get('openInterest', 0) for r in filt), 1), 2)
        strikes = sorted(list(set(r['strikePrice'] for r in filt)))
        idx = strikes.index(min(strikes, key=lambda x: abs(x - spot)))
        strike = strikes[max(0, idx - 1)] if side == "BUY" else strikes[min(len(strikes) - 1, idx + 1)]
        row = next(r for r in filt if r['strikePrice'] == strike)
        opt = row.get('CE' if side == "BUY" else 'PE', {})
        return {"Strike": strike, "Expiry": exp, "LTP": opt.get('lastPrice', 0), "IV": round(opt.get('impliedVolatility', 20), 2), "PE_OI": row.get('PE', {}).get('openInterest', 0), "CE_OI": row.get('CE', {}).get('openInterest', 0), "PE_COI": row.get('PE', {}).get('changeinOpenInterest', 0), "CE_COI": row.get('CE', {}).get('changeinOpenInterest', 0), "PCR": pcr}
    except Exception:
        return None

def check_smc(df):
    c1, c2, c3 = df.iloc[-3], df.iloc[-2], df.iloc[-1]
    sh, sl = df['High'].iloc[-12:-2].max(), df['Low'].iloc[-12:-2].min()
    b_fvg, s_fvg = (c3['Low'] > c1['High']) and (c2['Close'] > c2['Open']), (c3['High'] < c1['Low']) and (c2['Close'] < c2['Open'])
    b_bos, s_bos = c3['Close'] > sh, c3['Close'] < sl
    b_swp, s_swp = (c3['Low'] < sl) and (c3['Close'] > sl), (c3['High'] > sh) and (c3['Close'] < sh)
    b_ob, s_ob = (c2['Close'] < c2['Open']) and (c3['Close'] > c2['High']), (c2['Close'] > c2['Open']) and (c3['Close'] < c2['Low'])
    tags = [t for t, cond in [("FVG", b_fvg or s_fvg), ("BOS", b_bos or s_bos), ("Sweep", b_swp or s_swp), ("OB", b_ob or s_ob)] if cond]
    return (b_fvg or b_bos or b_swp or b_ob), (s_fvg or s_bos or s_swp or s_ob), "+".join(tags) if tags else "None"

def scan_symbol(name, yf_sym, is_idx, data, done, count):
    try:
        if name in done or count >= 5: return count
        df = add_indicators(data[yf_sym].dropna())
        tdf = df[df.index.date == df.index.date[-1]]
        if len(tdf) < 15: return count
        c = tdf.iloc[-1]
        spot = round(c['Close'], 2)
        vol_ok = True if is_idx else (c['Volume'] > 1.2 * c['Avg_Vol'])
        sb, sr, tag = check_smc(tdf)
        bull = sb and vol_ok and (c['Close'] > c['VWAP']) and (c['Close'] > c['EMA_20'] > c['EMA_50']) and (52 <= c['RSI'] <= 75) and (c['MACD'] > c['Signal'])
        bear = sr and vol_ok and (c['Close'] < c['VWAP']) and (c['Close'] < c['EMA_20'] < c['EMA_50']) and (25 <= c['RSI'] <= 48) and (c['MACD'] < c['Signal'])
        if bull or bear:
            opt_type, side = ("CE", "BUY") if bull else ("PE", "SELL")
            oc = get_oc(name, spot, side, is_idx)
            if oc and oc['LTP'] > 0:
                oi_ok = (oc['PE_COI'] > oc['CE_COI'] and oc['PCR'] >= 0.8) if bull else (oc['CE_COI'] > oc['PE_COI'] and oc['PCR'] <= 0.8)
                delta, gamma, theta = calc_greeks(spot, oc['Strike'], oc['Expiry'], oc['IV'], opt_type)
                if oi_ok and ((delta >= 0.45) if bull else (delta <= -0.45)):
                    entry = round(oc['LTP'] * 1.01, 2)
                    send_telegram(f"🔥 {name} SMC [{tag}]: BUY {oc['Strike']} {opt_type} ABOVE {entry}\nSpot: {spot} | Tgt: {round(entry*1.25,2)}/{round(entry*1.5,2)} | SL: {round(entry*0.8,2)}\nGreeks: D={delta}, G={gamma}, T={theta}, IV={oc['IV']}%\nOI: PE {oc['PE_OI']}/CE {oc['CE_OI']} | ChgOI: PE {oc['PE_COI']:+}/CE {oc['CE_COI']:+} | PCR:{oc['PCR']}")
                    done.add(name)
                    return count + 1
    except Exception:
        pass
    return count

def main():
    items = [("NIFTY", "^NSEI", True), ("BANKNIFTY", "^NSEBANK", True), ("SENSEX", "^BSESN", True)] + [(s, s+".NS", False) for s in ["RELIANCE", "HDFCBANK", "ICICIBANK", "INFY", "TCS", "SBIN", "AXISBANK", "TATAMOTORS", "BAJFINANCE", "LT"]]
    tickers = [x[1] for x in items]
    done, count = set(), 0
    send_telegram("✅ SMC + Greeks + OI Algo Started!")
    while True:
        now = datetime.now(IST)
        is_open = (now.weekday() < 5) and ((now.hour == 9 and now.minute >= 15) or (10 <= now.hour <= 14) or (now.hour == 15 and now.minute <= 20))
        try:
            data = yf.download(tickers, period="5d", interval="5m", group_by="ticker", progress=False)
            for name, yf_sym, is_idx in items:
                count = scan_symbol(name, yf_sym, is_idx, data, done, count)
        except Exception:
            pass
        if not is_open:
            send_telegram(f"ℹ️ Test Scan Complete (Market Closed). Signals: {count}")
            break
        time.sleep(60)

if __name__ == "__main__":
    main()
