"""สรุปแจ้งเตือนรายวันของพอร์ตจำลองตามสัญญาณ (ข้อความสั้น สำหรับส่งอีเมล/แชท)
ใช้:  python tools/daily_alert.py            -> SET100
      python tools/daily_alert.py TH US     -> หลายตลาด
พิมพ์ข้อความออกทางหน้าจอ (UTF-8) และบันทึกไว้ที่ files/daily_alert.txt
"""
import logging
import os
import sys
import warnings

warnings.filterwarnings("ignore")
logging.getLogger("streamlit").setLevel(logging.ERROR)
for _n in ("streamlit.runtime.caching.cache_data_api", "streamlit.runtime.scriptrunner_utils.script_run_context"):
    logging.getLogger(_n).setLevel(logging.ERROR)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_portfolio import alert_text  # noqa: E402

if __name__ == "__main__":
    markets = tuple(a.upper() for a in sys.argv[1:]) or ("TH",)
    text = alert_text(markets)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "files", "daily_alert.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)
