# Stock Dashboard (Streamlit + Yahoo Finance)

Dashboard ติดตามหุ้นไทย (SET100/SET50) หุ้นสหรัฐฯ (Dow 30, Nasdaq-100, S&P 500) กลุ่มอุตสาหกรรมสหรัฐฯ และดัชนีทั่วโลก
พร้อมรายงานประจำวัน สัญญาณเทคนิค จุดขาย X7 อารมณ์ตลาด สัดส่วนหุ้น-พันธบัตร และผล backtest

- เว็บจริง: https://apimukai-stock-dashboard.streamlit.app
- ข้อมูลจาก Yahoo Finance ผ่าน yfinance · อาจดีเลย์ตามตลาด · เพื่อการศึกษา ไม่ใช่คำแนะนำการลงทุน

## แท็บในหน้าเว็บ

| แท็บ | มีอะไร |
|---|---|
| 💳 การ์ดราคาหุ้น | หน้าแรก · แถวราคา Watchlist แบ่งหมวด (ดัชนี / หุ้นและ ETF / กลุ่มอุตสาหกรรมสหรัฐฯ / ทองคำ คริปโต ค่าเงิน) สลับการ์ด/ตารางได้ · การ์ดหุ้นตามชุดที่เลือก |
| 📰 รายงานประจำวัน | บทสรุปบนสุด · ถึงจุดขาย/ใกล้จุดขาย (พอร์ตจำลอง X7) · สัญญาณซื้อใหม่ทุกตลาด · อะไรเปลี่ยนจากฉบับก่อน · อารมณ์ตลาด · สัดส่วนที่กฎให้ถือ · สถานะดัชนี · ดาวน์โหลด PDF · ย้อนดูรายงานที่บันทึกไว้ |
| 🗺️ ภาพรวมตลาด | ภาพรวมหุ้นในชุดที่เลือก / แผนที่ดัชนีทั่วโลก |
| 🧭 สัญญาณเทคนิค | 4 ตลาด: 🇹🇭 SET100 · 🇺🇸 S&P 500 · 🏭 US Sector (ETF 11 กลุ่ม) · ⭐ รายชื่อของฉัน · กรอบหุ้นเด่น สัญญาณซื้อใหม่ (✅ = หนุน ≥ 2 + โมเมนตัม 20% บนสุด) ตาราง Spectrum กราฟพร้อมจุดขาย X7 และผลจริงจากบันทึก |
| 🔥 US Sector Heatmap | ผลตอบแทนรายกลุ่ม · Treemap S&P 500 · Breadth · กราฟหมุนเวียนของกลุ่ม (RRG) + ตารางสรุปโซน |
| ⏪ ย้อนหลัง & Backtest | ทดสอบกลยุทธ์ย้อนหลัง |
| 🌡️ ดัชนีอารมณ์ตลาด | คะแนนกลัว/โลภ 0–100 (ตลาดสหรัฐฯ) · สัญญาณเตือนเครดิต + breadth · กฎ B (MA200 + อารมณ์) |
| ⚖️ สัดส่วนหุ้น-พันธบัตร | สูตร 3 ชั้น: Valuation (EYG) + แนวโน้ม 10 เดือน + กลัวสุดขีด |
| 🔎 ข้อมูลพื้นฐาน | ข้อมูลบริษัท งบ มุมมองนักวิเคราะห์ (ดัชนีใช้ข้อมูลจาก ETF ที่อิงดัชนี) |
| 📈 กราฟราคา | กราฟเร็ว (แท่งเทียน เส้นค่าเฉลี่ย จุดสัญญาณ ปุ่มเต็มจอ) หรือ TradingView · ค่าเริ่มต้น 5 ปี · จุดขาย X7 เปิดอัตโนมัติ ใส่ราคาซื้อแล้วหาวันที่ให้ |
| 📊 เปรียบเทียบผลตอบแทน | เทียบผลตอบแทนหลายสินทรัพย์ (เริ่มต้น = 100) |

**กฎขาย X7** = stop −8% (ราคาต่ำสุดแตะ = ขาย) + trailing = ราคาปิดสูงสุดหลังซื้อ − 3×ATR(14) (ปิดต่ำกว่า = ขายราคาเปิดวันถัดไป)

## รันบนเครื่องตัวเอง

```bash
pip install -r requirements.txt
streamlit run tools/stock_dashboard.py
```

หรือดับเบิลคลิก `tools/run_dashboard.bat`

## ขึ้นเว็บด้วย Streamlit Community Cloud (ฟรี)

1. เข้า https://share.streamlit.io แล้ว login ด้วยบัญชี GitHub
2. กด **Create app** → **Deploy a public app from GitHub**
3. เลือก repo นี้ · Branch: `main` · Main file path: `tools/stock_dashboard.py`
4. **Advanced settings** → Python version: `3.12`
5. กด **Deploy** รอประมาณ 2–5 นาที จะได้ลิงก์ `https://<ชื่อแอป>.streamlit.app`

- `requirements.txt` = แพ็กเกจ Python (รวม `fpdf2` + `uharfbuzz` สำหรับ PDF ภาษาไทย)
- `packages.txt` = แพ็กเกจระบบที่ Streamlit Cloud ติดตั้งให้ (`fonts-tlwg-loma-ttf` ฟอนต์ไทยสำหรับ PDF)
- ทุกครั้งที่มีการ push ขึ้น `main` (รวมถึงตอนที่ GitHub Actions อัปเดตข้อมูล) เว็บจะอัปเดตเอง

## การอัปเดตข้อมูล

GitHub Actions (`.github/workflows/update-data.yml`) รันทุกวันจันทร์–ศุกร์ ตั้งไว้ 05:30 น. แต่ GitHub มักเริ่มช้า **จริงราว 10:00–11:30 น. (เวลาไทย)**
สั่งรันทันทีได้ที่แท็บ **Actions** ใน GitHub → **Update market data** → **Run workflow**

| ข้อมูล | อัปเดตอย่างไร |
|---|---|
| ราคาหุ้น กราฟ ข้อมูลพื้นฐาน นักวิเคราะห์ | ดึงสดจาก Yahoo ทุกครั้งที่เปิดเว็บ |
| `files/assets_prices.csv` (ราคาปิดดัชนี/สินทรัพย์ · ประวัติ SET Index) | GitHub Actions ทุกวันทำการ (`fetch_assets.py`) |
| `files/sp500_valuation_monthly.csv` (P/E และปันผล S&P 500) | GitHub Actions ทุกวันทำการ (`fetch_valuation.py`) ไฟล์สำรองของแท็บสัดส่วนหุ้น-พันธบัตร |
| `files/signal_log/` (บันทึกกลุ่มเด่น + สัญญาณซื้อใหม่รายวันทุกตลาด) | GitHub Actions (`snapshot_signals.py`) · ถ้า Yahoo ส่งราคาไม่ครบ จะรอแล้วดึงใหม่สูงสุด 2 รอบ |
| `files/signal_cache/` (ผลคำนวณสัญญาณล่วงหน้า ให้หน้าเว็บเปิดเร็ว) | GitHub Actions รอบเดียวกัน · เวลาอัปเดตจริงอยู่ใน `updated_at.txt` |
| `files/daily_report/<วันที่>.json` (รายงานประจำวันย้อนหลัง) | GitHub Actions (`snapshot_report.py`) หลังขั้นตอนสัญญาณ |
| `files/us_indices.csv` (รายชื่อ S&P 500, Nasdaq-100, Dow) | GitHub Actions ทุกวันที่ 1 ของเดือน (`fetch_us_lists.py`) |
| `files/set100.csv` (รายชื่อ SET100/SET50) | **แก้เอง** ปีละ 2 ครั้ง (ม.ค./ก.ค.) ตามประกาศของ set.or.th |
| `files/set100_sectors.csv` (กลุ่มธุรกิจ SET100) | รันเอง `python tools/fetch_set_sectors.py` เมื่อรายชื่อ SET100 เปลี่ยน |
| `files/my_list.csv` (⭐ รายชื่อของฉัน) · `files/us_sectors.csv` (🏭 US Sector) | แก้เองเมื่ออยากเพิ่ม/ลดรายชื่อ (ใช้ชื่อแบบ Yahoo) |
| `files/world_indices.csv` (ดัชนีทั่วโลก) | แก้เองเมื่ออยากเพิ่ม/ลดดัชนี |
| Watchlist เริ่มต้น | แก้ `DEFAULT_WATCHLIST` ใน `tools/stock_dashboard.py` |

> **หมายเหตุสำหรับเครื่องนี้:** scheduled task "US Top Gainers" ดึงราคาสินทรัพย์ลง `files/local_assets/` (ไม่อยู่ใน git)
> ห้ามรัน `fetch_assets.py` ใส่โฟลเดอร์ `files/` โดยตรง เพราะ `files/assets_prices.csv` เป็นของ GitHub Actions แก้ในเครื่องแล้วจะชนกันตอน pull

## โครงสร้างไฟล์

```
tools/
  stock_dashboard.py      หน้าหลัก (ไฟล์ที่ Streamlit รัน) · Watchlist · การ์ด · กราฟ · เปรียบเทียบ
  daily_report.py         แท็บรายงานประจำวัน + PDF
  set_signals.py          สัญญาณเทคนิค (กฎ 4 ชั้น) · กลุ่มเด่น · สัญญาณซื้อใหม่ · บันทึก/ผลจริง
  tv_chart.py             กราฟเร็ว (Lightweight Charts) · TradingView · จุดขาย X7
  market_mood.py          ดัชนีอารมณ์ตลาด · สัญญาณเตือน · กฎ B
  market_allocation.py    สัดส่วนหุ้น-พันธบัตร 3 ชั้น
  sector_heatmap.py       Heatmap / Breadth / Rotation กลุ่มอุตสาหกรรมสหรัฐฯ
  history_backtest.py     แท็บย้อนหลัง & Backtest
  stock_profile.py        ข้อมูลพื้นฐาน/นักวิเคราะห์รายหุ้น
  index_fundamentals.py   ข้อมูลพื้นฐานของดัชนี (จาก ETF ที่อิงดัชนี)
  world_markets.py        แผนที่โลก/ดัชนีรายประเทศ
  mobile_ui.py            ปรับหน้าตาจอมือถือ (แท็บหลายแถว ราคา 2 คอลัมน์ ปุ่ม ↑ เมนู)
  snapshot_signals.py     (Actions) บันทึกสัญญาณ + ผลคำนวณล่วงหน้า
  snapshot_report.py      (Actions) บันทึกรายงานประจำวัน
  fetch_assets.py         (Actions) อัปเดต files/assets_prices.csv
  fetch_valuation.py      (Actions) อัปเดต files/sp500_valuation_monthly.csv
  fetch_us_lists.py       (Actions) อัปเดต files/us_indices.csv
  fetch_set_sectors.py    (รันเอง) อัปเดต files/set100_sectors.csv
files/                    ไฟล์ข้อมูล CSV / JSON
.github/workflows/        GitHub Actions อัปเดตข้อมูลอัตโนมัติ
requirements.txt          แพ็กเกจ Python
packages.txt              แพ็กเกจระบบสำหรับ Streamlit Cloud (ฟอนต์ไทย)
```
