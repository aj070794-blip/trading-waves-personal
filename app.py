import time, os, csv, requests, pytz
import yfinance as yf
import numpy as np
from datetime import datetime, timedelta
from scipy.stats import norm

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "8324365824:AAG70bG421h4V2x96lY0zO7w8T4B6f0n5gA")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "5972025836")
IST = pytz.timezone("Asia/Kolkata")
LOG_FILE = "smc_trade_log.csv"

FNO_150 = {
    "ABB":125,"ABBOTINDIA":20,"ABCAPITAL":2700,"ABFRL":1300,"ACC":150,"ADANIENSOL":625,"ADANIENT":300,"ADANIGREEN":375,"ADANIPORTS":400,"ALKEM":100,
    "AMBUJACEM":900,"ANGELONE":250,"APOLLOHOSP":125,"APOLLOTYRE":1700,"ASHOKLEY":2500,"ASIANPAINT":200,"ASTRAL":325,"ATUL":100,"AUBANK":1000,"AUROPHARMA":550,
    "AXISBANK":625,"BAJAJ-AUTO":75,"BAJAJFINSV":500,"BAJFINANCE":125,"BALKRISIND":300,"BANDHANBNK":2800,"BANKBARODA":2925,"BATAINDIA":375,"BEL":2850,"BERGEPAINT":1320,
    "BHARATFORG":500,"BHARTIARTL":475,"BHEL":2625,"BIOCON":2500,"BOSCHLTD":25,"BPCL":1800,"BRITANNIA":100,"BSE":375,"BSOFT":1000,"CANBK":6750,
    "CANFINHOME":975,"CDSL":700,"CHAMBLFERT":950,"CHOLAFIN":625,"CIPLA":325,"COALINDIA":2100,"COFORGE":75,"COLPAL":175,"CONCOR":1000,"COROMANDEL":350,
    "CROMPTON":1800,"CUB":5000,"CUMMINSIND":150,"CYIENT":300,"DABUR":1250,"DALBHARAT":275,"DEEPAKNTR":300,"DELHIVERY":1625,"DIVISLAB":100,"DIXON":50,
    "DLF":825,"DRREDDY":625,"EICHERMOT":175,"ESCORTS":150,"EXIDEIND":1800,"FEDERALBNK":5000,"GAIL":4575,"GLENMARK":725,"GMRAIRPORT":5625,"GNFC":1300,
    "GODREJCP":500,"GODREJPROP":225,"GRANULES":1000,"GRASIM":250,"GUJGASLTD":1250,"HAL":150,"HAVELLS":500,"HCLTECH":350,"HDFCAMC":150,"HDFCBANK":550,
    "HDFCLIFE":1100,"HEROMOTOCO":150,"HINDALCO":1400,"HINDCOPPER":2650,"HINDPETRO":2025,"HINDUNILVR":300,"HUDCO":2775,"ICICIBANK":700,"ICICIGI":250,"ICICIPRULI":750,
    "IDEA":40000,"IDFCFIRSTB":7500,"IEX":3750,"IGL":1375,"INDHOTEL":1000,"INDIACEM":2900,"INDIAMART":150,"INDIGO":150,"INDUSINDBK":500,"INDUSTOWER":1700,
    "INFY":400,"IOC":4875,"IPCALAB":650,"IRCTC":875,"IRFC":4250,"ITC":1600,"JINDALSTEL":625,"JIOFIN":2350,"JKCEMENT":125,"JSWENERGY":750,
    "JSWSTEEL":675,"JUBLFOOD":1250,"KALYANKJIL":1175,"KEI":150,"KOTAKBANK":400,"KPITTECH":400,"LALPATHLAB":150,"LAURUSLABS":1700,"LICHSGFIN":1000,"LICI":700,
    "LT":150,"LTIM":150,"LTTS":100,"LUPIN":425,"M&M":350,"M&MFIN":2000,"MANAPPURAM":3000,"MARICO":1200,"MARUTI":50,"MAXHEALTH":525,
    "MCX":200,"METROPOLIS":200,"MFSL":400,"MGL":400,"MOTHERSON":6150,"MPHASIS":275,"MRF":5,"MUTHOOTFIN":275,"NATIONALUM":3750,"NAUKRI":75,
    "NAVINFLUOR":175,"NESTLEIND":250,"NHPC":6400,"NMDC":4500,"NTPC":1500,"OBEROIRLTY":350,"OFSS":75,"ONGC":1925,"PAGEIND":15,"PEL":750
}

def send_telegram(msg, reply_to=None):
    p = {"chat_id": CHAT_ID, "text": msg}
    if reply_to: p["reply_to_message_id"] = reply_to
    try:
        return requests.post(f"https://telegram.org{BOT_TOKEN}/sendMessage", json=p, timeout=10).json().get("result", {}).get("message_id")
    except Exception:
        return None

def record_stats(name, strike, opt_type, entry, exit_p, lot, status):
    exists = os.path.isfile(LOG_FILE)
    pnl = round((exit_p - entry) * lot)
    with open(LOG_FILE, "a", newline="") as f:
        w = csv.writer(f)
        if not exists: w.writerow(["Date", "Symbol", "Strike", "Type", "Entry", "Exit", "PnL", "Status"])
        w.writerow([datetime.now(IST).strftime("%Y-%m-%d %H:%M"), name, strike, opt_type, entry, exit_p, pnl, status])
    wins, total, net_pnl = 0, 0, 0
    with open(LOG_FILE, "r") as f:
        for r in csv.DictReader(f):
            total += 1
            val = float(r["PnL"])
            net_pnl += val
            if val > 0: wins += 1
    return pnl, (round((wins / total) * 100, 1) if total > 0 else 0.0), wins, total, round(net_pnl)

def add_indicators(df):
    df = df.copy()
    df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['EMA_50'] = df['Close'].ewm(span=50, adjust=False).mean()
    d = df['Close'].diff()
    df['RSI'] = 100 - (100 / (1 + ((d.where(d > 0, 0)).rolling(14).mean() / (-d.where(d < 0, 0)).rolling(14).mean().replace(0, np.nan))))
    df['MACD'] = df['Close'].ewm(span=12, adjust=False).mean() - df['Close'].ewm(span=26, adjust=False).mean()
    df['Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    tp = (df['High'] + df['Low'] + df['Close']) / 3
    df['VWAP'] = (tp * df['Volume']).groupby(df.index.date).cumsum() / df['Volume'].groupby(df.index.date).cumsum()
    df['Avg_Vol'] = df['Volume'].rolling(20).mean()
    return df

def calc_greeks(spot, strike, expiry_str, iv, opt_type):
    try:
        T = max((datetime.strptime(expiry_str, "%d-%b-%Y").replace(hour=15, minute=30, tzinfo=IST) - datetime.now(IST)).total_seconds() / (365 * 24 * 3600), 1e-5)
        sig = max(iv / 100.0, 0.05)
        d1 = (np.log(spot / strike) + (0.07 + 0.5 * sig**2) * T) / (sig * np.sqrt(T))
        return (round(norm.cdf(d1), 2) if opt_type == "CE" else round(norm.cdf(d1) - 1, 2)), round(norm.pdf(d1) / (spot * sig * np.sqrt(T)), 4), round((-(spot * norm.pdf(d1) * sig) / (2 * np.sqrt(T))) / 365, 2)
    except Exception:
        return (0.55 if opt_type == "CE" else -0.55), 0.001, -5.0

def get_oc(symbol, spot, side, is_idx, fixed_strike=None):
    if symbol == "SENSEX":
        atm = round(spot / 100) * 100
        strike = fixed_strike if fixed_strike else (atm - 100 if side == "BUY" else atm + 100)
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
        strike = fixed_strike if fixed_strike else (strikes[max(0, idx - 1)] if side == "BUY" else strikes[min(len(strikes) - 1, idx + 1)])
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

def track_trades(active, data, stats):
    for name in list(active.keys()):
        t = active[name]
        if t.get("closed"): continue
        try:
            spot = round(data[t["yf"]]['Close'].dropna().iloc[-1], 2)
            oc = get_oc(name, spot, t["side"], t["is_idx"], t["strike"])
            if not oc or oc['LTP'] <= 0: continue
            ltp = oc['LTP']
            if not t["trig"] and ltp >= t["entry"]:
                t["trig"] = True
                send_telegram(f"✅ ENTRY ACTIVE: {name} {t['strike']} {t['type']} @ {ltp}", t["mid"])
            elif t["trig"]:
                if ltp >= t["t2"]:
                    pnl, wp, w, tot, npnl = record_stats(name, t['strike'], t['type'], t['entry'], ltp, t['lot'], "T2")
                    stats.update({"wp": wp, "w": w, "tot": tot, "npnl": npnl})
                    send_telegram(f"🏆 FULL PROFIT BOOKED (T2): {name} {t['strike']} {t['type']} @ {ltp}\n💵 P&L: +₹{pnl} | 🎯 Win Rate: {wp}% ({w}/{tot})", t["mid"])
                    t["closed"] = True
                elif ltp >= t["t1"] and not t["t1_hit"]:
                    t["t1_hit"], t["sl"] = True, t["entry"]
                    send_telegram(f"💰 BOOK 50% PROFIT (T1): {name} {t['strike']} {t['type']} @ {ltp} | Trail SL to {t['entry']}", t["mid"])
                elif ltp <= t["sl"]:
                    pnl, wp, w, tot, npnl = record_stats(name, t['strike'], t['type'], t['entry'], ltp, t['lot'], "TRAIL" if t["t1_hit"] else "SL")
                    stats.update({"wp": wp, "w": w, "tot": tot, "npnl": npnl})
                    send_telegram(f"{'🛡️ TRAIL EXIT' if t['t1_hit'] else '🛑 SL HIT'}: {name} {t['strike']} {t['type']} @ {ltp}\n💵 P&L: ₹{pnl} | 🎯 Win Rate: {wp}% ({w}/{tot})", t["mid"])
                    t["closed"] = True
        except Exception:
            pass

def scan_symbol(name, yf_sym, is_idx, lot, data, active, count):
    try:
        if name in active or count >= 8: return count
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
                    t1, t2, sl = round(entry*1.25, 2), round(entry*1.5, 2), round(entry*0.8, 2)
                    mid = send_telegram(f"🔥 {name} SMC [{tag}]: BUY {oc['Strike']} {opt_type} ABOVE {entry}\nSpot: {spot} | Tgt: {t1}/{t2} | SL: {sl}\nGreeks: D={delta}, G={gamma}, T={theta}, IV={oc['IV']}%\nOI: PE {oc['PE_OI']}/CE {oc['CE_OI']} | ChgOI: PE {oc['PE_COI']:+}/CE {oc['CE_COI']:+} | PCR:{oc['PCR']}")
                    active[name] = {"yf": yf_sym, "is_idx": is_idx, "side": side, "strike": oc['Strike'], "type": opt_type, "entry": entry, "t1": t1, "t2": t2, "sl": sl, "lot": lot, "mid": mid, "trig": False, "t1_hit": False, "closed": False}
                    return count + 1
    except Exception:
        pass
    return count

def main():
    items = [("NIFTY", "^NSEI", True, 75), ("BANKNIFTY", "^NSEBANK", True, 30), ("SENSEX", "^BSESN", True, 20)] + [(s, s+".NS", False, lot) for s, lot in FNO_150.items()]
    tickers = [x[1] for x in items]
    active, count, stats = {}, 0, {"wp": 0.0, "w": 0, "tot": 0, "npnl": 0}
    send_telegram("✅ 150 F&O + Indices SMC + Greeks + OI + Win% Started!")
    while True:
        now = datetime.now(IST)
        is_open = (now.weekday() < 5) and ((now.hour == 9 and now.minute >= 15) or (10 <= now.hour <= 14) or (now.hour == 15 and now.minute <= 20))
        try:
            data = yf.download(tickers, period="5d", interval="5m", group_by="ticker", progress=False)
            track_trades(active, data, stats)
            for name, yf_sym, is_idx, lot in items:
                count = scan_symbol(name, yf_sym, is_idx, lot, data, active, count)
        except Exception:
            pass
        if not is_open:
            send_telegram(f"📊 Session Summary:\nSignals: {count} | Closed: {stats['tot']} | Win Rate: {stats['wp']}% ({stats['w']}/{stats['tot']}) | Net P&L: ₹{stats['npnl']}")
            break
        time.sleep(120)

if __name__ == "__main__":
    main()


