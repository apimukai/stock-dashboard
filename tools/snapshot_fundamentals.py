"""สำเนาข้อมูลพื้นฐานจาก Yahoo Finance -> files/fundamentals/ (info.json = หุ้นรายตัว, etf.json = ETF ที่ใช้แทนดัชนี)
ใช้เป็นข้อมูลสำรองของแท็บข้อมูลพื้นฐาน เมื่อ Yahoo ปฏิเสธคำขอจากเซิร์ฟเวอร์ Streamlit Cloud (IP ร่วมกับแอปอื่น โดนจำกัดบ่อย)
GitHub Actions เรียกทุกวันทำการ แต่จะดึงใหม่เฉพาะเมื่อสำเนาเก่ากว่า MAX_AGE_DAYS วัน (ข้อมูลพื้นฐานเปลี่ยนช้า และกันไฟล์ใน repo โตเร็ว)
รันเอง: python tools/snapshot_fundamentals.py [--force]
"""
import datetime as dt
import json
import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
FILES = os.path.join(HERE, "..", "files")
OUT = os.path.join(FILES, "fundamentals")
MAX_AGE_DAYS = 6

import pandas as pd  # noqa: E402
import yfinance as yf  # noqa: E402

# ช่องที่แท็บข้อมูลพื้นฐานใช้ (เก็บเฉพาะนี้ ไฟล์จะได้ไม่ใหญ่)
FIELDS = ["quoteType", "shortName", "longName", "currency", "sector", "industry", "country", "website",
          "fullTimeEmployees", "longBusinessSummary", "currentPrice", "regularMarketPrice", "previousClose",
          "regularMarketPreviousClose", "fiftyTwoWeekHigh", "fiftyTwoWeekLow", "marketCap", "beta", "trailingPE",
          "forwardPE", "pegRatio", "trailingPegRatio", "priceToBook", "enterpriseToEbitda", "trailingEps", "forwardEps",
          "earningsGrowth", "revenueGrowth", "profitMargins", "returnOnAssets", "returnOnEquity", "debtToEquity",
          "currentRatio", "freeCashflow", "totalRevenue", "payoutRatio", "dividendYield", "fiveYearAvgDividendYield",
          "lastDividendValue", "exDividendDate", "heldPercentInsiders", "heldPercentInstitutions", "targetMeanPrice",
          "targetHighPrice", "targetLowPrice", "recommendationMean", "recommendationKey", "numberOfAnalystOpinions"]
ETF_FIELDS = ["longName", "trailingPE", "yield", "totalAssets", "ytdReturn", "netExpenseRatio", "currency"]


def info(sym: str, tries: int = 3) -> dict:
    for k in range(tries):
        try:
            i = yf.Ticker(sym).info or {}
            if len(i) > 5:
                return i
        except Exception:
            pass
        time.sleep(2 * (k + 1))
    return {}


def _clean(v):
    if isinstance(v, float) and v != v:
        return None
    return v


def equities() -> list:
    syms = []
    s = pd.read_csv(os.path.join(FILES, "set100.csv"), comment="#", encoding="utf-8-sig")
    syms += list(s["yahoo"])
    u = pd.read_csv(os.path.join(FILES, "us_indices.csv"), comment="#")
    syms += list(u["yahoo"])
    for f in ("my_list.csv",):
        p = os.path.join(FILES, f)
        if os.path.exists(p):
            syms += list(pd.read_csv(p, comment="#", encoding="utf-8-sig")["yahoo"])
    # หุ้นใน Watchlist เริ่มต้น (ไม่รวมดัชนี/ค่าเงิน/สินค้าโภคภัณฑ์/คริปโต)
    try:
        src = open(os.path.join(HERE, "stock_dashboard.py"), encoding="utf-8").read()
        a = src.index("DEFAULT_WATCHLIST = [")
        wl = eval(src[a + len("DEFAULT_WATCHLIST = "):src.index("]", a) + 1])
        syms += [x for x in wl if not x.startswith("^") and not x.endswith(("=F", "=X", "-USD"))]
    except Exception:
        pass
    return list(dict.fromkeys(syms))


def etfs() -> list:
    w = pd.read_csv(os.path.join(FILES, "world_indices.csv"), comment="#", encoding="utf-8-sig")
    e = [x for x in w["etf"].dropna() if isinstance(x, str) and x and x != "SET50"]
    return list(dict.fromkeys(e + ["THD"]))


def etf_record(etf: str) -> dict:
    t = yf.Ticker(etf)
    i = info(etf)
    rec = {"info": {k: _clean(i.get(k)) for k in ETF_FIELDS} if i else {}}
    try:
        fd = t.funds_data
        top = fd.top_holdings
        rec["top"] = {"symbol": list(top.index), "name": list(top["Name"]), "pct": [float(x) for x in top["Holding Percent"]]}
        eq = fd.equity_holdings
        rec["eq"] = {str(ix): _clean(float(eq.loc[ix].iloc[0])) if pd.notna(eq.loc[ix].iloc[0]) else None for ix in eq.index}
        rec["sectors"] = {k: float(v) for k, v in (fd.sector_weightings or {}).items()}
        rec["desc"] = fd.description or ""
    except Exception:
        pass
    return rec


def main(force: bool = False):
    os.makedirs(OUT, exist_ok=True)
    p_info = os.path.join(OUT, "info.json")
    if not force and os.path.exists(p_info):
        try:
            upd = pd.Timestamp(json.load(open(p_info, encoding="utf-8"))["updated"])
            age = (pd.Timestamp.now(tz="UTC") - upd).days
            if age < MAX_AGE_DAYS:
                print(f"fundamentals: สำเนาอายุ {age} วัน ยังไม่ต้องดึงใหม่")
                return
        except Exception:
            pass
    t0 = time.time()
    syms = equities()
    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(info, syms))
    data = {s: {k: _clean(i.get(k)) for k in FIELDS if i.get(k) is not None} for s, i in zip(syms, res) if i}
    print(f"fundamentals: หุ้น {len(data)}/{len(syms)} ตัว · {time.time() - t0:.0f} วินาที")
    if len(data) < len(syms) * 0.5:
        print("fundamentals: ได้ข้อมูลไม่ถึงครึ่ง ไม่บันทึกทับสำเนาเดิม")
        sys.exit(1)
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    json.dump({"updated": now, "data": data}, open(p_info, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    e = {x: etf_record(x) for x in etfs()}
    json.dump({"updated": now, "data": e}, open(os.path.join(OUT, "etf.json"), "w", encoding="utf-8"),
              ensure_ascii=False, separators=(",", ":"))
    print(f"fundamentals: ETF {sum(1 for v in e.values() if v.get('top'))}/{len(e)} ตัว · รวม {time.time() - t0:.0f} วินาที")


if __name__ == "__main__":
    main(force="--force" in sys.argv)
