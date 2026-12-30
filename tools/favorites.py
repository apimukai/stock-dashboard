"""❤️ หุ้นที่ชอบ + โน้ต เก็บใน localStorage ของเบราว์เซอร์ผู้ใช้ (เซิร์ฟเวอร์ไม่เก็บอะไร · แต่ละเครื่อง/เบราว์เซอร์แยกกัน)
ทาง 2 ฝั่ง: Python ส่งคำสั่งแก้ทีละรายการ (ops) ให้ JS เขียน · JS ส่งข้อมูลทั้งชุดกลับเมื่อไม่ตรงกับที่ Python มี
กราฟในหน้าเปรียบเทียบ (iframe) เขียน localStorage เองได้ -> เหตุการณ์ storage แจ้งกลับมาที่หน้าหลัก
รายการ = {"h": กดหัวใจไหม, "n": โน้ต, "d": วันที่เริ่มเก็บ, "p": ราคาวันนั้น} · เลิกกดหัวใจแล้วโน้ตยังอยู่ · ไม่มีทั้งหัวใจและโน้ต = ลบทิ้ง
"""
import datetime as dt
import json
import math
import uuid
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

STORE_KEY = "sd_favs"
MAX_ITEMS, MAX_NOTE = 300, 2000

_SYNC_JS = """
export default function(component) {
  const { data, setStateValue } = component;
  const K = '%s';
  const read = () => { try { const o = JSON.parse(localStorage.getItem(K) || '{}'); return o && typeof o === 'object' && !Array.isArray(o) ? o : {}; } catch (e) { return {}; } };
  const norm = o => JSON.stringify(Object.keys(o).sort().map(k => [k, !!o[k].h, o[k].n || '', o[k].d || '', o[k].p == null ? null : o[k].p]));
  const done = window.__favOps = window.__favOps || new Set();
  const ops = (data.ops || []).filter(x => !done.has(x.id));
  let ok = true;
  if (ops.length) {
    const o = read();
    ops.forEach(x => { if (x.val) o[x.sym] = x.val; else delete o[x.sym]; });
    try { localStorage.setItem(K, JSON.stringify(o)); ops.forEach(x => done.add(x.id)); } catch (e) { ok = false; }
  } else { try { localStorage.setItem(K + '_t', '1'); localStorage.removeItem(K + '_t'); } catch (e) { ok = false; } }
  if (ok !== data.ok) setStateValue('ok', ok);
  let sent = norm(data.cur || {});
  const push = () => { const o = read(), s = norm(o); if (s !== sent) { sent = s; setStateValue('favs', JSON.stringify(o)); } };
  if (ok) push();
  const on = e => { if (e.key === K || e.key === null) push(); };
  window.addEventListener('storage', on);
  return () => window.removeEventListener('storage', on);
}
""" % STORE_KEY

_sync = st.components.v2.component("stock_favorites_sync", js=_SYNC_JS)


def _clean(o) -> dict:
    """ข้อมูลจากเบราว์เซอร์/ไฟล์สำรอง -> รูปแบบที่ถูกต้องเท่านั้น"""
    out = {}
    for s, x in (o.items() if isinstance(o, dict) else ()):
        if not isinstance(s, str) or not 0 < len(s) <= 20 or not isinstance(x, dict) or len(out) >= MAX_ITEMS:
            continue
        h, n, p = bool(x.get("h")), str(x.get("n") or "")[:MAX_NOTE], x.get("p")
        if not h and not n.strip():
            continue
        p = p if isinstance(p, (int, float)) and not isinstance(p, bool) and math.isfinite(p) else None
        out[s] = {"h": h, "n": n, "d": str(x.get("d") or "")[:10], "p": p}
    return out


def favs() -> dict:
    return st.session_state.setdefault("favs", {})


def _received():
    raw = st.session_state["fav_sync"].get("favs")
    try:
        st.session_state["favs"] = _clean(json.loads(raw))
    except (TypeError, ValueError):
        pass


def sync_favorites():
    """เรียกครั้งเดียวต่อการรันหน้า ก่อนวาดแท็บ"""
    ss = st.session_state
    ok = ss["fav_sync"].get("ok", True) if "fav_sync" in ss else True
    _sync(key="fav_sync", data={"ops": ss.get("fav_ops", []), "cur": favs(), "ok": ok},
          default={"favs": None, "ok": True}, on_favs_change=_received, on_ok_change=lambda: None)


def _put(sym: str, item):
    """แก้ 1 รายการทั้งใน session และส่งคำสั่งให้เบราว์เซอร์บันทึก"""
    ss, item = st.session_state, _clean({sym: item}).get(sym) if item else None
    if item:
        favs()[sym] = item
    else:
        favs().pop(sym, None)
    ss["fav_ops"] = ss.get("fav_ops", [])[-(MAX_ITEMS + 50):] + [{"id": uuid.uuid4().hex, "sym": sym, "val": item}]


def _new(price):
    return {"h": False, "n": "", "d": f"{dt.datetime.now(ZoneInfo('Asia/Bangkok')):%Y-%m-%d}",
            "p": None if price is None or pd.isna(price) else round(float(price), 4)}


def _toggle(sym, price):
    x = dict(favs().get(sym) or _new(price))
    x["h"] = not x["h"]
    _put(sym, x)


def _note(sym, key, price):
    _put(sym, {**(favs().get(sym) or {**_new(price), "h": True}), "n": st.session_state[key]})  # พิมพ์โน้ต = เก็บหุ้นให้ด้วย


def heart_button(sym: str, place: str, price=None):
    on = bool(favs().get(sym, {}).get("h"))
    st.button("❤️ ชอบแล้ว" if on else "🤍 เก็บเป็นหุ้นที่ชอบ", key=f"fav_h_{place}_{sym}", on_click=_toggle, args=(sym, price),
              help="เก็บไว้ในเบราว์เซอร์เครื่องนี้ · ดูทั้งหมดที่แท็บ ❤️ หุ้นที่ชอบ")


def note_area(sym: str, place: str, price=None):
    ss, key, n = st.session_state, f"fav_n_{place}_{sym}", favs().get(sym, {}).get("n", "")
    if ss.get(key + "_src") != n or key not in ss:  # โน้ตถูกแก้จากที่อื่น (กราฟ/แท็บอื่น) -> แสดงค่าล่าสุด
        ss[key] = ss[key + "_src"] = n
    st.text_area(f"โน้ต {sym.replace('.BK', '')}", key=key, height=80, max_chars=MAX_NOTE, on_change=_note, args=(sym, key, price),
                 placeholder="พิมพ์โน้ตที่นี่ เช่น รอย่อแถว 45 / ซื้อเพราะงบดี · แตะนอกช่องเพื่อบันทึก", label_visibility="collapsed")


def fav_box(sym: str, place: str, price=None):
    """ปุ่มหัวใจ + ช่องโน้ต ใช้ในแท็บกราฟราคาและแท็บสัญญาณ"""
    heart_button(sym, place, price)
    if sym in favs():
        note_area(sym, place, price)


def _restore():
    ss = st.session_state
    f = ss.get("fav_file")
    if f is None:
        return
    try:
        new = _clean(json.loads(f.getvalue().decode("utf-8-sig")))
    except (ValueError, UnicodeDecodeError):
        new = {}
    for s, x in new.items():
        _put(s, x)
    ss["fav_msg"] = ("ok", f"กู้คืนแล้ว {len(new)} ตัว") if new else ("bad", "ไฟล์นี้ไม่ใช่ไฟล์สำรองของหุ้นที่ชอบ จึงไม่ได้เปลี่ยนอะไร")


def render_favorites_tab(names: dict, tab_compare: str):
    ss, F = st.session_state, favs()
    st.markdown("#### ❤️ หุ้นที่ชอบและโน้ตของฉัน")
    if "fav_sync" in ss and ss["fav_sync"].get("ok") is False:
        st.warning("เบราว์เซอร์นี้ไม่ยอมให้เก็บข้อมูล (เช่น โหมดไม่ระบุตัวตน) · ปิดหน้าเว็บแล้วรายการจะหาย")
    if "fav_msg" in ss:
        k, m = ss.pop("fav_msg")
        (st.success if k == "ok" else st.error)(m)
    syms = sorted(F)
    syms.sort(key=lambda s: F[s]["d"], reverse=True)  # เก็บล่าสุดก่อน · ไม่เรียงตามหัวใจ แถวจะได้ไม่กระโดดตอนกด
    if not syms:
        st.info("ยังไม่มีหุ้นที่ชอบ · กด 🤍 ได้ที่แท็บ 📈 กราฟราคา, 🧭 สัญญาณเทคนิค หรือบนกราฟในแท็บ 📊 เปรียบเทียบกราฟ")
    else:
        from compare_charts import GRID_MAX, _verdicts
        from set_signals import load_many
        with st.spinner("กำลังดึงราคา ..."):
            try:
                px = load_many(tuple(sorted(syms)), "5y")
            except Exception:
                px = {}
        vd = _verdicts()

        def compare():
            ss["cmp_picks"], ss["cmp_mode"], ss["cmp_page"] = syms[:GRID_MAX], "▦ แยกกราฟ", 0
            ss["main_tabs"] = tab_compare

        st.button(f"▦ ดูกราฟทุกตัวพร้อมแผน ({min(len(syms), GRID_MAX)})", on_click=compare, type="primary", key="fav_cmp")
        for s in syms:
            x, c = F[s], px[s]["Close"].dropna() if s in px else pd.Series(dtype=float)
            last = float(c.iloc[-1]) if len(c) else None
            day = (last / float(c.iloc[-2]) - 1) if len(c) > 1 else None
            col = lambda v: f":{'green' if v >= 0 else 'red'}[{v:+.2%}]"
            with st.container(border=True, key=f"fav_row_{s}"):
                a, b = st.columns([1, 1.3])
                with a:
                    nm = names.get(s, "")
                    st.markdown(f"**{s.replace('.BK', '')}**" + (f" · {nm}" if nm and nm != s else ""))
                    bits = [f"**{last:,.2f}** {col(day) if day is not None else ''}" if last is not None else "ไม่มีราคา"]
                    if vd.get(s):
                        bits.append(vd[s])
                    st.markdown(" · ".join(bits))
                    if x["d"]:
                        since = f"เก็บไว้เมื่อ {pd.to_datetime(x['d'], errors='coerce'):%d/%m/%Y}" if pd.notna(pd.to_datetime(x["d"], errors="coerce")) else ""
                        if since and x["p"]:
                            since += f" ที่ {x['p']:,.2f}" + (f" · ตั้งแต่นั้น {col(last / x['p'] - 1)}" if last else "")
                        st.caption(since)
                    with st.container(horizontal=True, gap="small"):
                        heart_button(s, "tab", last)
                        st.button("📈 กราฟ", key=f"fav_go_{s}", on_click=lambda s=s: ss.__setitem__("goto_sym", s))
                with b:
                    note_area(s, "tab", last)
        st.caption("เลิกกดหัวใจแล้วโน้ตยังอยู่ · ถ้าลบโน้ตด้วย หุ้นจะหายจากรายการ · 🟢 ผลอ่าน = จากราคาปิดล่าสุดที่คำนวณไว้")
    with st.expander("💾 สำรองและย้ายไปเครื่องอื่น"):
        st.caption("รายการนี้เก็บอยู่ในเบราว์เซอร์เครื่องนี้เท่านั้น มือถือกับคอมจึงแยกกัน และจะหายถ้าล้างข้อมูลเบราว์เซอร์ · "
                   "ดาวน์โหลดไฟล์สำรองไว้ แล้วเปิดไฟล์นี้บนอีกเครื่องเพื่อย้ายรายการ")
        st.download_button("⬇️ ดาวน์โหลดไฟล์สำรอง", json.dumps(F, ensure_ascii=False, indent=1).encode("utf-8"), disabled=not F,
                           file_name=f"favorites_{dt.date.today():%Y-%m-%d}.json", mime="application/json", key="fav_dl")
        st.file_uploader("กู้คืนจากไฟล์สำรอง (รวมกับรายการเดิม · หุ้นที่ซ้ำใช้ค่าจากไฟล์)", type="json", key="fav_file", on_change=_restore)


FAV_CSS = """
.hb{font-size:16px;line-height:1;padding:3px 5px;border:0;background:none;cursor:pointer;color:inherit}
.nb{font-size:12px} .fn textarea{width:100%;box-sizing:border-box;min-height:70px;resize:vertical;font:inherit;font-size:16px;padding:6px 8px;
 border:1px solid rgba(128,128,128,.45);border-radius:6px;background:transparent;color:inherit} .fn i{font-style:normal;font-size:11px;opacity:.7}
"""

# ปุ่มหัวใจและโน้ตบนกราฟในหน้าเปรียบเทียบ (เขียน localStorage ชุดเดียวกัน)
FAV_JS = """
const FK = '%s', FMAX = %d;
""" % (STORE_KEY, MAX_NOTE) + r"""
const favRead = () => { try { const o = JSON.parse(localStorage.getItem(FK) || '{}'); return o && typeof o === 'object' && !Array.isArray(o) ? o : {}; } catch (e) { return {}; } };
function favSet(A, ch) {
  const o = favRead(), s = A.C.sym, d = new Date(), p2 = n => String(n).padStart(2, '0');
  const x = Object.assign({h: false, n: '', d: `${d.getFullYear()}-${p2(d.getMonth() + 1)}-${p2(d.getDate())}`, p: A.C.last}, o[s] || (ch.n !== undefined ? {h: true} : {}), ch);
  if (x.h || x.n.trim()) o[s] = x; else delete o[s];
  let ok = true; try { localStorage.setItem(FK, JSON.stringify(o)); } catch (e) { ok = false; }
  items.forEach(B => B.fav && B.fav()); return ok;
}
function favInit(A) {
  const hb = A.cell.querySelector('.hb'), nb = A.cell.querySelector('.nb'), box = document.createElement('div');
  box.className = 'fn'; box.innerHTML = `<h4>โน้ตของฉัน</h4><textarea maxlength="${FMAX}" placeholder="พิมพ์โน้ตที่นี่ บันทึกให้เอง"></textarea><i></i>`;
  A.cell.querySelector('.plan .pa').after(box);
  const ta = box.querySelector('textarea'), msg = box.querySelector('i'); let tm = 0;
  A.fav = () => {
    const x = favRead()[A.C.sym] || {}; hb.textContent = x.h ? '❤️' : '🤍'; hb.setAttribute('aria-pressed', !!x.h);
    hb.title = x.h ? 'เอาออกจากหุ้นที่ชอบ' : 'เก็บเป็นหุ้นที่ชอบ';
    nb.textContent = x.n ? '📝' : ''; nb.title = x.n || '';
    if (document.activeElement !== ta && !tm) ta.value = x.n || '';
  };
  const save = () => { if (!tm) return; clearTimeout(tm); tm = 0; msg.textContent = favSet(A, {n: ta.value}) ? 'บันทึกแล้ว' : 'บันทึกไม่ได้ เบราว์เซอร์ไม่ยอมให้เก็บข้อมูล'; };
  hb.onclick = () => favSet(A, {h: !(favRead()[A.C.sym] || {}).h});
  ta.oninput = () => { msg.textContent = 'กำลังพิมพ์ ...'; clearTimeout(tm); tm = setTimeout(save, 1000); };
  ta.onblur = save; window.addEventListener('pagehide', save);
  A.fav();
}
window.addEventListener('storage', e => { if (e.key === FK || e.key === null) items.forEach(A => A.fav()); });
"""
