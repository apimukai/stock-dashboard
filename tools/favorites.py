"""❤️ หุ้นที่ชอบ + โน้ต เก็บใน localStorage ของเบราว์เซอร์ผู้ใช้ (เซิร์ฟเวอร์ไม่เก็บอะไร · แต่ละเครื่อง/เบราว์เซอร์แยกกัน)
ทาง 2 ฝั่ง: Python ส่งคำสั่งแก้ทีละรายการ (ops) ให้ JS เขียน · JS ส่งข้อมูลทั้งชุดกลับเมื่อไม่ตรงกับที่ Python มี
กราฟในหน้าเปรียบเทียบ (iframe) เขียน localStorage เองได้ -> เหตุการณ์ storage แจ้งกลับมาที่หน้าหลัก
รายการ = {"h": กดหัวใจไหม, "n": โน้ต, "d": วันที่เริ่มเก็บ, "p": ราคาวันนั้น, "b": ราคาซื้อของผู้ใช้, "bd": วันที่ซื้อ}
เลิกกดหัวใจแล้วโน้ต/ข้อมูลซื้อยังอยู่ · ไม่เหลืออะไรเลย = ลบทิ้ง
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
MIN_DAY = dt.date(2000, 1, 1)


def _today() -> dt.date:
    return dt.datetime.now(ZoneInfo("Asia/Bangkok")).date()  # เซิร์ฟเวอร์ใช้ UTC -> ช่วงเช้ามืดของไทยวันที่จะช้าไป 1 วัน


_SYNC_JS = """
export default function(component) {
  const { data, setStateValue } = component;
  const K = '%s';
  const read = () => { try { const o = JSON.parse(localStorage.getItem(K) || '{}'); return o && typeof o === 'object' && !Array.isArray(o) ? o : {}; } catch (e) { return {}; } };
  const norm = o => JSON.stringify(Object.keys(o).sort().map(k => [k, !!o[k].h, o[k].n || '', o[k].d || '', o[k].p == null ? null : o[k].p, o[k].b || null, o[k].bd || '']));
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
  if (ok) {  // ย้ายราคาซื้อที่เคยกรอกในแผงแผน (คีย์แบบเก่า) มารวมในรายการนี้
    const old = Object.keys(localStorage).filter(k => k.startsWith('cmp_plan_'));
    if (old.length) {
      const o = read(), t = new Date(Date.now() + 7 * 36e5).toISOString().slice(0, 10);
      old.forEach(k => { try { const v = JSON.parse(localStorage.getItem(k)), s = k.slice(9);
        if (v && (v.d || v.p) && !(o[s] && (o[s].b || o[s].bd))) o[s] = Object.assign({h: true, n: '', d: t, p: null}, o[s], {b: +v.p || null, bd: v.d || ''}); } catch (e) {} localStorage.removeItem(k); });
      localStorage.setItem(K, JSON.stringify(o));
    }
    push();
  }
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
        num = lambda v: v if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0 else None
        h, n, b, bd = bool(x.get("h")), str(x.get("n") or "")[:MAX_NOTE], num(x.get("b")), str(x.get("bd") or "")[:10]
        t = pd.to_datetime(bd, format="%Y-%m-%d", errors="coerce")
        bd = bd if pd.notna(t) and MIN_DAY <= t.date() <= _today() else ""
        if not (h or n.strip() or b or bd):
            continue
        out[s] = {"h": h, "n": n, "d": str(x.get("d") or "")[:10], "p": num(x.get("p")), "b": b, "bd": bd}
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
    return {"h": False, "n": "", "d": f"{_today():%Y-%m-%d}",
            "p": None if price is None or pd.isna(price) else round(float(price), 4), "b": None, "bd": ""}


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


def _buy(sym, kp, kd, price):
    ss = st.session_state
    x = favs().get(sym) or {**_new(price), "h": True}
    _put(sym, {**x, "b": ss[kp] or None, "bd": f"{ss[kd]:%Y-%m-%d}" if ss[kd] else ""})


def buy_inputs(sym: str, price=None):
    """ราคาซื้อ + วันที่ซื้อของผู้ใช้ (ชุดเดียวกับช่องในแผงแผนตอนเต็มจอ)"""
    ss, x = st.session_state, favs().get(sym, {})
    kp, kd, src = f"fav_bp_{sym}", f"fav_bd_{sym}", (x.get("b"), x.get("bd", ""))
    if ss.get(kp + "_src") != src or kp not in ss:
        d = pd.to_datetime(src[1], errors="coerce")
        ss[kp], ss[kd], ss[kp + "_src"] = src[0], None if pd.isna(d) else d.date(), src
    a, b = st.columns(2)
    a.number_input("ราคาซื้อของฉัน", key=kp, min_value=0.0, format="%.2f", placeholder="ว่าง = ราคาเปิดวันนั้น",
                   on_change=_buy, args=(sym, kp, kd, price))
    b.date_input("วันที่ซื้อ", key=kd, max_value=_today(), min_value=MIN_DAY, format="DD/MM/YYYY",
                 on_change=_buy, args=(sym, kp, kd, price))


def my_position(df, x: dict) -> dict:
    """สถานะไม้ของผู้ใช้ตามกฎ X7 · {} = ไม่ได้ใส่วันที่ซื้อ"""
    from trade_plan import NEAR
    from tv_chart import x7_exit
    if not x.get("bd"):
        return {"msg": "ใส่วันที่ซื้อด้วย เพื่อคำนวณเส้นขาย"} if x.get("b") else {}
    r = x7_exit(df, x["bd"], x.get("b")) if df is not None and len(df) else {"ok": False, "msg": "ไม่มีราคาย้อนหลัง"}
    if not r.get("ok"):
        return {"msg": "คำนวณเส้นขายไม่ได้: วันที่ซื้ออยู่นอกช่วงราคาที่มี หรือหุ้นมีประวัติราคาสั้นเกินไป"}
    ex, line = r["exit"], max(r["stop"], r["trail_now"]) if pd.notna(r["trail_now"]) else r["stop"]
    out = {"entry": r["entry"], "date": r["entry_date"], "line": line, "ret": r["last"] / r["entry"] - 1, "gap": (r["last"] / line - 1) * 100}
    if ex is None:
        near = out["gap"] <= NEAR
        return {**out, "act": "warn" if near else "hold", "head": "ถือแบบระวัง" if near else "ถือ",
                "text": f"ราคาลงอีก {max(1 - line / r['last'], 0):.1%} ถึงเส้นขาย"}
    if ex.get("date") is None:
        return {**out, "act": "sell", "head": "ขาย", "text": "ปิดหลุดเส้น trailing แล้ว · ขายที่ราคาเปิดวันทำการถัดไป"}
    return {**out, "act": "sell", "head": "ขาย", "text": f"ตามกฎต้องขายไปแล้วเมื่อ {pd.Timestamp(ex['date']):%d/%m/%Y} ที่ {ex['price']:,.2f} "
            f"({ex['price'] / r['entry'] - 1:+.1%}) · ถ้าขายแล้วให้ล้างราคาและวันที่ซื้อ"}


ACT_ICON = {"sell": "🔴", "warn": "🟠", "buy": "🟢", "hold": "🔵", "wait": "⚪", "avoid": "⛔"}
ACT_COLOR = {"sell": "red", "warn": "orange", "buy": "green", "hold": "blue", "wait": "gray", "avoid": "red"}


def _rank(mine: dict, plan: dict) -> tuple:
    """ลำดับ "ต้องดูก่อน": ไม้ของเราที่ต้องขาย -> ใกล้เส้นขาย -> สัญญาณซื้อ -> ถือ (ใกล้เส้นขายก่อน) -> รอ"""
    if mine.get("act"):
        return {"sell": 0, "warn": 1, "hold": 4}[mine["act"]], mine["gap"]
    a = plan.get("act")
    gap = (plan["px"]["c"][-1] / plan["line"] - 1) * 100 if plan.get("line") else 0
    return {"buy": 2, "sell": 3, "warn": 3, "hold": 5, "wait": 6, "avoid": 7}.get(a, 8), gap


def render_favorites_tab(names: dict, tab_compare: str, get_history=None):
    ss, F = st.session_state, favs()
    st.markdown("#### ❤️ หุ้นที่ชอบและโน้ตของฉัน")
    if "fav_sync" in ss and ss["fav_sync"].get("ok") is False:
        st.warning("เบราว์เซอร์นี้ไม่ยอมให้เก็บข้อมูล (เช่น โหมดไม่ระบุตัวตน) · ปิดหน้าเว็บแล้วรายการจะหาย")
    if "fav_msg" in ss:
        k, m = ss.pop("fav_msg")
        (st.success if k == "ok" else st.error)(m)
    syms = sorted(F)
    syms.sort(key=lambda s: F[s]["d"], reverse=True)  # เก็บล่าสุดก่อน
    if not syms:
        st.info("ยังไม่มีหุ้นที่ชอบ · กด 🤍 ได้ที่แท็บ 📈 กราฟราคา, 🧭 สัญญาณเทคนิค หรือบนกราฟในแท็บ 📊 เปรียบเทียบกราฟ")
    else:
        from compare_charts import GRID_MAX, _naive
        from set_signals import load_many
        from trade_plan import is_partial, trade_plan
        plans, mine, px = {}, {}, {}
        with st.spinner("กำลังดึงราคาและคำนวณแผน ..."):
            try:
                px = load_many(tuple(sorted(syms)), "5y")
            except Exception:
                px = {}
            for s in syms:
                df = px.get(s)
                try:
                    plans[s] = trade_plan(s, f"{df.index[-1]:%Y-%m-%d}", float(df["Close"].iloc[-1]), is_partial(s, df.index[-1]), _px=df) if df is not None else {}
                except Exception:
                    plans[s] = {}
                if df is None and get_history is not None:  # หุ้นเข้าใหม่/ดัชนี SET: มีแค่ราคา ยังทำแผนไม่ได้
                    try:
                        h = get_history(s, "1y", "1d")
                        px[s] = df = _naive(h) if h is not None and len(h) else None
                    except Exception:
                        pass
                mine[s] = my_position(df, F[s])

        def compare():
            ss["cmp_picks"], ss["cmp_mode"], ss["cmp_page"] = syms[:GRID_MAX], "▦ แยกกราฟ", 0
            ss["main_tabs"] = tab_compare

        todo = {a: [s.replace(".BK", "") for s in syms if (mine[s] if mine[s].get("act") else plans[s]).get("act") == a] for a in ("sell", "warn", "buy")}
        lab = {"sell": "ต้องขาย", "warn": "ใกล้เส้นขาย", "buy": "สัญญาณซื้อ"}
        st.markdown("**วันนี้ต้องดู:** " + (" · ".join(f"{ACT_ICON[a]} {lab[a]} {len(v)} ตัว ({', '.join(v)})" for a, v in todo.items() if v)
                                         or "ไม่มีตัวที่ต้องขาย ใกล้เส้นขาย หรือมีสัญญาณซื้อ"))
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            order = st.segmented_control("เรียงตาม", ["ต้องดูก่อน", "เก็บล่าสุด"], default="ต้องดูก่อน", key="fav_sort", label_visibility="collapsed")
            st.button(f"▦ ดูกราฟทุกตัวพร้อมแผน ({min(len(syms), GRID_MAX)})", on_click=compare, type="primary", key="fav_cmp")
        if order != "เก็บล่าสุด":
            syms.sort(key=lambda s: _rank(mine[s], plans[s]))
        for s in syms:
            x, q, my = F[s], plans[s], mine[s]
            c = px[s]["Close"].dropna() if px.get(s) is not None else pd.Series(dtype=float)
            last = float(c.iloc[-1]) if len(c) else None
            day = (last / float(c.iloc[-2]) - 1) if len(c) > 1 else None
            col = lambda v: f":{'green' if v > -5e-5 else 'red'}[{(v if abs(v) >= 5e-5 else 0):+.2%}]"
            with st.container(border=True, key=f"fav_row_{s}"):
                a, b = st.columns([1, 1.1])
                with a:
                    nm = names.get(s, "")
                    st.markdown(f"**{s.replace('.BK', '')}**" + (f" · {nm}" if nm and nm != s else "")
                                + (f"  \n**{last:,.2f}** {col(day) if day is not None else ''}" if last is not None else "  \nไม่มีราคา"))
                    if my.get("act"):
                        st.markdown(f"{ACT_ICON[my['act']]} :{ACT_COLOR[my['act']]}[**{my['head']}**] · กำไร/ขาดทุน {col(my['ret'])} · เส้นขาย **{my['line']:,.2f}**")
                        st.caption(f"ซื้อ {my['date']:%d/%m/%Y} ที่ {my['entry']:,.2f} · {my['text']}")
                    else:
                        if q:
                            st.markdown(f"{ACT_ICON[q['act']]} :{ACT_COLOR[q['act']]}[**{q['head']}**]"
                                        + (f" · เส้นขายของระบบ **{q['line']:,.2f}**" if q.get("line") else "")
                                        + (f" · อาจเกิดสัญญาณซื้อถ้าปิดราว **{q['trig']:,.2f}** ขึ้นไป" if q.get("trig") else ""))
                            st.caption(q["why"])
                        else:
                            st.caption("ยังทำแผนไม่ได้ (ราคาย้อนหลังไม่พอ)")
                        if my.get("msg"):
                            st.caption("⚠️ " + my["msg"])
                    day0 = pd.to_datetime(x["d"], errors="coerce")
                    if pd.notna(day0):
                        st.caption(f"เก็บไว้เมื่อ {day0:%d/%m/%Y}" + (f" ที่ {x['p']:,.2f}" + (f" · ตั้งแต่นั้น {col(last / x['p'] - 1)}" if last else "") if x["p"] else ""))
                    with st.container(horizontal=True, gap="small"):
                        heart_button(s, "tab", last)
                        st.button("📈 กราฟ", key=f"fav_go_{s}", on_click=lambda s=s: ss.__setitem__("goto_sym", s))
                with b:
                    buy_inputs(s, last)
                    note_area(s, "tab", last)
        st.caption("ใส่วันที่ซื้อแล้ว แผนจะคิดจากไม้ของคุณ (stop −8% และ trailing 3×ATR) · ไม่ใส่ = แผนตามกฎของระบบ · ไม่ใช่คำแนะนำการลงทุน · "
                   "หุ้นจะหายจากรายการเมื่อไม่มีทั้งหัวใจ โน้ต และข้อมูลการซื้อ")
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
  const x = Object.assign({h: false, n: '', d: `${d.getFullYear()}-${p2(d.getMonth() + 1)}-${p2(d.getDate())}`, p: A.C.last, b: null, bd: ''}, o[s] || (ch.h === undefined ? {h: true} : {}), ch);
  if (x.h || x.n.trim() || x.b || x.bd) o[s] = x; else delete o[s];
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
    if (A.buySync) A.buySync();
  };
  const save = () => { if (!tm) return; clearTimeout(tm); tm = 0; msg.textContent = favSet(A, {n: ta.value}) ? 'บันทึกแล้ว' : 'บันทึกไม่ได้ เบราว์เซอร์ไม่ยอมให้เก็บข้อมูล'; };
  hb.onclick = () => favSet(A, {h: !(favRead()[A.C.sym] || {}).h});
  ta.oninput = () => { msg.textContent = 'กำลังพิมพ์ ...'; clearTimeout(tm); tm = setTimeout(save, 1000); };
  ta.onblur = save; window.addEventListener('pagehide', save);
  A.fav();
}
window.addEventListener('storage', e => { if (e.key === FK || e.key === null) items.forEach(A => A.fav()); });
"""
