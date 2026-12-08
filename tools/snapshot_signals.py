"""บันทึกรายชื่อหุ้นที่ติดสัญญาณเด่นประจำวัน -> files/signal_log/<set100|sp500>_<ปี>.csv
เก็บเฉพาะหุ้นที่ติดกลุ่ม 🚀 โมเมนตัม / 💪 แข็งแกร่ง / 🌱 น่าติดตาม / ◆ กรอบม่วง / ★ น่าจับตา หรือได้ผลอ่าน "ซื้อ"
ใช้กฎชุดเดียวกับแท็บสัญญาณเทคนิค (tools/set_signals.py) · รันซ้ำวันเดียวกันจะเขียนทับข้อมูลวันนั้น
GitHub Actions รันทุกวันทำการหลังตลาดสหรัฐฯ ปิด · รันเองได้: python tools/snapshot_signals.py
"""
import datetime as dt
import os
import sys
import warnings
import logging

warnings.filterwarnings("ignore")
logging.getLogger("streamlit").setLevel(logging.ERROR)  # ใช้ st.cache_data นอก Streamlit ได้ แต่จะมีคำเตือนเยอะ

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pandas as pd  # noqa: E402
import set_signals as S  # noqa: E402


def universe(market: str) -> tuple:
    if market in S.LIST_CSV:
        return tuple(S.load_list(market)["yahoo"])
    if market == "TH":
        df = pd.read_csv(os.path.join(S.FILES, "set100.csv"), comment="#", encoding="utf-8-sig")
        return tuple(df["yahoo"])
    df = pd.read_csv(os.path.join(S.FILES, "us_indices.csv"), comment="#")
    return tuple(df.loc[df["sp500"] == 1, "yahoo"])


CLOSE = {"TH": ("Asia/Bangkok", 17, 0), "US": ("America/New_York", 16, 30), "MY": ("America/New_York", 16, 30),
         "SEC": ("America/New_York", 16, 30)}  # เวลาที่ถือว่าตลาดปิดแล้ว


def last_closed_day(market: str):
    """ถ้าตอนนี้ตลาดยังเปิดอยู่ (หรือยังไม่ถึงเวลาปิด) ให้ใช้ถึงเมื่อวาน เพื่อไม่บันทึกราคาระหว่างวัน"""
    from zoneinfo import ZoneInfo
    tz, hh, mm = CLOSE[market]
    now = dt.datetime.now(ZoneInfo(tz))
    if (now.hour, now.minute) < (hh, mm):
        return now.date() - dt.timedelta(days=1)
    return None  # ปิดแล้ว ใช้ราคาล่าสุดได้เลย


RETRY_WAIT = 90  # วินาที · รอให้ Yahoo ส่งแท่งล่าสุดครบก่อนดึงใหม่
RETRIES = 2


def table_with_retry(syms: tuple, market: str, asof):
    """คำนวณตารางสัญญาณ · ถ้ามีหุ้นที่แท่งล่าสุดช้ากว่าตัวอื่น (Yahoo ส่งไม่ครบตอนดึง) ให้รอแล้วดึงราคาใหม่ทั้งชุด
    เพื่อให้ทุกหุ้นใช้ราคาปิดวันเดียวกัน (อันดับโมเมนตัมคิดเทียบทั้งชุด จึงดึงใหม่ทั้งชุด ไม่ใช่เฉพาะตัวที่ขาด)"""
    import time
    for attempt in range(RETRIES + 1):
        t = S.signal_table(syms, "D", market, asof)
        live = t[~t["stale"]]
        lag = live[live["date"] < live["date"].max()]
        if lag.empty or attempt == RETRIES:
            if len(lag):
                print(f"{S.LOG_KEY[market]}: ยังมี {len(lag)} หุ้นที่ราคาช้ากว่าวันล่าสุด: {', '.join(lag['symbol'].head(15))}")
            return t
        print(f"{S.LOG_KEY[market]}: {len(lag)} หุ้นราคาช้ากว่าวันล่าสุด ({', '.join(lag['symbol'].head(8))}) "
              f"· รอ {RETRY_WAIT} วินาทีแล้วดึงใหม่ (รอบ {attempt + 1}/{RETRIES})")
        time.sleep(RETRY_WAIT)
        S.load_prices.clear()


def main():
    ok = 0
    for market in ("TH", "US", "SEC", "MY"):  # SEC/MY ต้องหลัง US (จัดอันดับโมเมนตัมเทียบผล S&P 500)
        try:
            syms, asof = universe(market), last_closed_day(market)
            t = table_with_retry(syms, market, asof)
            day, n = S.save_snapshot(t, market)
            print(f"{S.LOG_KEY[market]}: {day} บันทึก {n} หุ้น")
            # สัญญาณซื้อใหม่ (ไม่เกิน 3 วัน) ไว้ติดตามผลจริง (files/signal_log/newbuy_*.csv)
            nb = S.save_newbuy(S.newbuy_rows(t, market), market)
            print(f"{S.LOG_KEY[market]}: สัญญาณซื้อใหม่ {nb} หุ้น")
            # ผลคำนวณเต็มตาราง + ประวัติสมาชิกกลุ่ม ให้หน้าเว็บอ่านได้ทันที (files/signal_cache)
            h = S.membership_history(syms, market, asof, 60 if market == "TH" else 40)
            S.save_cache(t, h, market)
            print(f"{S.LOG_KEY[market]}: บันทึกผลคำนวณล่วงหน้า {len(t)} หุ้น · ประวัติ {h['date'].nunique()} วัน")
            if market in S.SNAP_MARKETS:  # สำเนาราคาย้อนหลังให้กราฟรายตัวเปิดเร็ว (files/price_cache)
                np_ = S.save_price_snapshot(S.load_prices(syms, S.period_of(market)), market)
                print(f"{S.LOG_KEY[market]}: บันทึกสำเนาราคา {np_} หุ้น")
            ok += 1
        except Exception as e:  # ตลาดหนึ่งพังไม่ให้กระทบอีกตลาด
            print(f"{S.LOG_KEY[market]}: ผิดพลาด {type(e).__name__}: {e}")
    if not ok:
        sys.exit(1)
    # เวลาที่อัปเดตจริง (GitHub มักเริ่มงานช้ากว่าเวลาที่ตั้งไว้หลายชั่วโมง) ให้หน้าเว็บแสดงตามจริง
    os.makedirs(S.CACHE_DIR, exist_ok=True)
    with open(os.path.join(S.CACHE_DIR, "updated_at.txt"), "w", encoding="utf-8") as f:
        f.write(dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))


if __name__ == "__main__":
    main()
