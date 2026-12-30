"""แผนรายตัว (ซื้อ / ถือ / ขาย / รอ ที่ราคาเท่าไร) สำหรับโหมดเต็มจอของหน้าเปรียบเทียบกราฟ
ใช้กฎเดิมของระบบทั้งหมด ไม่มีกฎใหม่:
- เข้าซื้อ: วันแรกที่ผลอ่านเปลี่ยนเป็น "ซื้อ" -> ซื้อราคาเปิดวันทำการถัดไป (ถือได้ทีละ 1 ไม้)
- ขาย: X7 = stop −8% ระหว่างวัน หรือปิดต่ำกว่าเส้น trailing 3×ATR แล้วขายที่ราคาเปิดวันถัดไป
"""
import json

import numpy as np
import pandas as pd
import streamlit as st

import set_signals as S
from tv_chart import X7_ATR, X7_STOP, eval_rows, x7_exit

LOOKBACK = 250     # แท่งย้อนหลังที่ไล่หาไม้ของระบบ
CALC_BARS = 400    # แท่งที่ส่งไปให้หน้าเว็บคำนวณ X7 จากราคาซื้อที่ผู้ใช้กรอก
NEAR = 2.0         # % · ห่างเส้นขายไม่เกินเท่านี้ = ใกล้หลุด (เท่ากับแท็บพอร์ตจำลอง)


def _d(t) -> str:
    return f"{pd.Timestamp(t):%d/%m/%Y}"


def system_trade(df: pd.DataFrame, rows: pd.DataFrame) -> dict:
    """ไล่ไม้ตามกฎจากอดีตถึงแท่งล่าสุด -> ไม้ล่าสุด: state = open / wait (รอเปิดวันถัดไป) / sell (รอขาย) / closed / none"""
    buy = rows["verdict"].eq("ซื้อ").to_numpy()
    out, busy = {"state": "none"}, None
    for j in range(1, len(rows)):
        if not buy[j] or buy[j - 1] or (busy is not None and rows.index[j] <= busy):
            continue
        sig = rows.index[j]
        after = df.index[df.index > sig]
        if not len(after):
            return {"state": "wait", "signal": sig}
        r = x7_exit(df, after[0])
        if not r.get("ok"):
            continue
        ex = r["exit"]
        out = {"state": "open" if ex is None else "sell" if ex.get("date") is None else "closed", "signal": sig, "x7": r}
        if out["state"] != "closed":
            return out
        busy = pd.Timestamp(ex["date"])
    return out


def next_buy_close(df: pd.DataFrame, up: float = 0.10, step: float = 0.005):
    """ราคาปิดวันถัดไปที่ต่ำที่สุด (ตั้งแต่ราคาล่าสุดขึ้นไปถึง +10%) ที่จะทำให้ผลอ่านเป็น "ซื้อ" · None = ยังไม่เกิด
    จำลองแท่งถัดไป: เปิดเท่าราคาปิดล่าสุด วอลุ่มเท่าเฉลี่ย 20 วัน"""
    p, vol = float(df["Close"].iloc[-1]), float(df["Volume"].tail(20).mean())
    day = df.index[-1] + pd.offsets.BDay(1)
    base = df[["Open", "High", "Low", "Close", "Volume"]]
    for k in range(int(round(up / step)) + 1):
        c = p * (1 + k * step)
        x = pd.concat([base, pd.DataFrame([[p, max(p, c), p, c, vol]], columns=base.columns, index=[day])])
        if S.evaluate(S.indicators(x), len(x) - 1)["verdict"] == "ซื้อ":
            return c
    return None


@st.cache_data(ttl=3600, show_spinner=False)
def trade_plan(sym: str, last_day: str, last_close: float, partial: bool, _px: pd.DataFrame) -> dict:
    """แผนของหุ้น 1 ตัว ณ แท่งล่าสุด · partial = ตลาดยังเปิด แท่งวันนี้ยังไม่ปิด"""
    df = _px.dropna(subset=["Close"])
    rows = eval_rows(sym, LOOKBACK, last_day, last_close, _px=df)
    if len(rows) < 20:
        return {}
    r, v = S.evaluate(S.indicators(df), len(df) - 1), rows["verdict"]
    P, verdict = float(df["Close"].iloc[-1]), v.iloc[-1]
    nb = ~v.eq("ซื้อ").to_numpy()[::-1]
    days = int(nb.argmax()) if nb.any() else len(v)
    T = system_trade(df, rows)
    stt, x7 = T["state"], T.get("x7")
    line = max(x7["stop"], x7["trail_now"]) if stt in ("open", "sell") else None
    cond = "ถ้าปิดตลาดวันนี้แล้วยังเป็นแบบนี้ " if partial else ""
    f = lambda x: f"{x:,.2f}"
    stop_new = f"ตั้งจุดขายขาดทุนที่ −{X7_STOP:.0%} จากราคาที่ซื้อได้จริง (ถ้าได้ราคานี้ = {f(P * (1 - X7_STOP))})"
    trig = None
    if stt == "wait":
        act, head = "buy", "ซื้อ"
        why = "ผลอ่านเพิ่งเปลี่ยนเป็น \"ซื้อ\""
        new = [f"{cond}ซื้อที่ราคาเปิดวันทำการถัดไป · ราคาล่าสุด {f(P)}", stop_new]
    elif stt == "sell":
        act, head = "sell", "ขาย"
        why = "ราคาปิดหลุดเส้น trailing ของระบบแล้ว"
        new = ["ยังไม่ซื้อ · รอสัญญาณซื้อรอบใหม่"]
    elif stt == "open":
        gap, down, e = (P / line - 1) * 100, max(1 - line / P, 0) * 100, x7["entry"]
        fresh = verdict == "ซื้อ" and days <= S.NEWBUY_MAX
        if gap <= NEAR:
            act, head, why = "warn", "ถือแบบระวัง", f"ราคาลงอีกแค่ {down:.1f}% ก็ถึงเส้นขาย"
        elif fresh:
            act, head, why = "buy", "ซื้อ", f"สัญญาณซื้อเพิ่งเกิด วันที่ {days} จาก {S.NEWBUY_MAX}"
        else:
            act, head, why = "hold", "ถือ", f"ระบบถืออยู่ · ราคาต้องลงอีก {down:.1f}% ถึงจะถึงเส้นขาย"
        at = f"ระบบซื้อไปแล้วเมื่อ {_d(x7['entry_date'])} ที่ {f(e)} (ตอนนี้ {P / e - 1:+.1%})"
        new = ([at, f"ยังอยู่ในช่วงสัญญาณใหม่ ซื้อตอนนี้จะได้ราคาต่างจากระบบ {P / e - 1:+.1%}", stop_new] if act == "buy" else
               [at, "ยังไม่ซื้อตาม · รอสัญญาณซื้อรอบใหม่ ไม่ไล่ราคา"])
        if act != "buy" and verdict != "ซื้อ":
            trig = next_buy_close(df)
            if trig:
                new.append(f"สัญญาณรอบใหม่: ถ้าวันทำการถัดไปปิดที่ประมาณ {f(trig)} ขึ้นไป ({trig / P - 1:+.1%})")
    else:
        bad = verdict in ("ไม่ซื้อ", "ขาย / ลดสถานะ")
        act, head = ("avoid", "ยังไม่ซื้อ") if bad else ("wait", "รอก่อน")
        why = f"ผลอ่านคือ \"{verdict}\" และระบบไม่ได้ถืออยู่"
        if verdict == "ซื้อ":
            new = ["ไม้ของสัญญาณรอบนี้ขายไปแล้วตามกฎ · รอให้ผลอ่านหลุดจาก \"ซื้อ\" แล้วกลับมาใหม่"]
        else:
            trig = next_buy_close(df)
            new = [f"ถ้าวันทำการถัดไปปิดที่ประมาณ {f(trig)} ขึ้นไป ({trig / P - 1:+.1%}) ผลอ่านมีโอกาสเปลี่ยนเป็น \"ซื้อ\"" if trig else
                   "แม้วันทำการถัดไปขึ้นถึง +10% ก็ยังไม่เกิดสัญญาณซื้อ ต้องรอให้ทรงราคาฟื้นก่อน",
                   "เกิดสัญญาณแล้วค่อยซื้อที่ราคาเปิดของวันถัดจากนั้น"]
    last = ""
    if stt == "closed":
        ex = x7["exit"]
        last = f"ไม้ล่าสุดของระบบ: ซื้อ {_d(x7['entry_date'])} ที่ {f(x7['entry'])} · ขาย {_d(ex['date'])} ที่ {f(ex['price'])} ({ex['price'] / x7['entry'] - 1:+.1%})"
    ema = r["ema"]
    pos = " · ".join(f"{'เหนือ' if P >= ema[n] else 'ต่ำกว่า'} EMA{n} ({f(ema[n])})" for n in (10, 50, 200))
    facts = [f"ผลอ่าน {verdict}" + (f" ต่อเนื่อง {days}{'+' if days >= len(v) else ''} วัน" if days else "") + f" · คะแนน {r['score']}",
             S.BOX[r["box"]][1], pos]
    if r["sup"]:
        facts.append("หนุน: " + ", ".join(r["sup"]))
    if r["warn"]:
        facts.append("เตือน: " + ", ".join(r["warn"]))
    # ราคาสำหรับคำนวณ X7 บนหน้าเว็บ (ATR คิดจากประวัติเต็ม ตัวเลขจึงตรงกับ x7_exit)
    o, h, l, c = (df[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    pc = np.r_[np.nan, c[:-1]]
    atr = pd.Series(np.nanmax(np.vstack([h - l, abs(h - pc), abs(l - pc)]), axis=0)).ewm(alpha=1 / 14, adjust=False).mean().to_numpy()
    n = min(CALC_BARS, len(df) - 14)
    R = lambda a: [None if pd.isna(z) else round(float(z), 5) for z in a[-n:]]
    return {"act": act, "head": head, "why": why, "new": new, "last": last, "facts": facts, "verdict": verdict, "days": days,
            "partial": partial, "asof": _d(df.index[-1]), "entry": f"{x7['entry_date']:%Y-%m-%d}" if stt in ("open", "sell") else "",
            "line": line, "trig": trig, "state": stt,
            "px": {"t": [f"{t:%Y-%m-%d}" for t in df.index[-n:]], "o": R(o), "h": R(h), "l": R(l), "c": R(c), "a": R(atr)}}


def is_partial(sym: str, last_day) -> bool:
    m = "TH" if str(sym).upper().endswith(".BK") else "US"
    today = pd.Timestamp.now(tz=S._tz_of(sym)).date()
    return bool(S.market_open(m) and pd.Timestamp(last_day).date() == today)


PLAN_CSS = """
.plan{display:none;font-size:13px;line-height:1.55}
body.full{overflow:auto} body.full .plan{display:block;padding:6px 8px 14px}
body.full.wide{overflow:hidden} body.full.wide .cell{display:grid;grid-template-columns:minmax(0,1fr) 340px;grid-template-rows:auto auto 1fr;column-gap:12px;height:100vh;box-sizing:border-box}
body.full.wide .plan{grid-column:2;grid-row:1/4;overflow-y:auto;border-left:1px solid rgba(128,128,128,.25)}
body.full.wide .hd,body.full.wide .lg,body.full.wide .ch{grid-column:1;min-width:0}
.pa{border-radius:8px;padding:9px 12px;margin-bottom:10px;background:rgba(128,128,128,.13)} .pa b{font-size:20px;display:block;line-height:1.35}
.pa.buy{background:rgba(38,166,154,.18)} .pa.hold{background:rgba(41,98,255,.14)} .pa.warn{background:rgba(255,152,0,.2)} .pa.sell,.pa.avoid{background:rgba(239,83,80,.17)}
.plan h4{font-size:13.5px;margin:12px 0 4px} .plan ul{margin:0;padding-left:18px} .plan li{margin:2px 0}
.pf{display:grid;grid-template-columns:1fr 1fr;gap:8px} .pf label{font-size:12px;opacity:.85}
.pf input{width:100%;box-sizing:border-box;font:inherit;font-size:16px;padding:6px 8px;margin-top:2px;border:1px solid rgba(128,128,128,.45);border-radius:6px;background:transparent;color:inherit;color-scheme:light dark}
.pm{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:8px} .pm div{border:1px solid rgba(128,128,128,.25);border-radius:8px;padding:6px 9px;font-size:12px}
.pm b{display:block;font-size:19px;font-variant-numeric:tabular-nums;line-height:1.35} .pm i{font-style:normal;opacity:.7;font-size:11px}
.ps{margin-top:8px;border-radius:8px;padding:7px 10px;background:rgba(128,128,128,.13)} .ps.ok{background:rgba(38,166,154,.18)} .ps.near{background:rgba(255,152,0,.2)} .ps.out{background:rgba(239,83,80,.17)}
.pr{font:inherit;font-size:12px;margin-top:6px;background:none;border:0;color:inherit;text-decoration:underline;cursor:pointer;padding:4px 0;opacity:.8}
.chip{font-size:12px;border-radius:6px;padding:0 7px;background:rgba(128,128,128,.15)} .chip.buy{background:rgba(38,166,154,.22)} .chip.hold{background:rgba(41,98,255,.16)} .chip.warn{background:rgba(255,152,0,.24)} .chip.sell,.chip.avoid{background:rgba(239,83,80,.2)}
.pn{font-size:11px;opacity:.7;margin-top:12px}
"""

PLAN_JS = """
const X7_STOP = %s, X7_ATR = %s, NEAR = %s;
""" % (json.dumps(X7_STOP), json.dumps(X7_ATR), json.dumps(NEAR)) + r"""
// ---- แผนรายตัว: คำนวณ X7 จากราคาซื้อ/วันที่ซื้อที่กรอก (กฎเดียวกับ x7_exit ใน tv_chart.py) ----
function x7(X, date, price) {
  let e = X.t.findIndex(t => t >= date);
  if (e < 0) return null;
  const p = price > 0 ? price : X.o[e], stop = p * (1 - X7_STOP);
  let hi = -Infinity, out = null; const trail = [];
  for (let t = e; t < X.t.length; t++) {
    if (X.l[t] <= stop) {
      out = {date: X.t[t], price: t > e ? Math.min(X.o[t], stop) : stop, why: 'แตะ stop −8%'};
      if (hi > -Infinity) trail.push([X.t[t], hi - X7_ATR * X.a[t]]);
      break;
    }
    hi = Math.max(hi, X.c[t]);
    const tl = hi - X7_ATR * X.a[t]; trail.push([X.t[t], tl]);
    if (X.c[t] < tl) { const n = t + 1 < X.t.length; out = {date: n ? X.t[t + 1] : null, price: n ? X.o[t + 1] : null, why: 'ปิดต่ำกว่าเส้น trailing'}; break; }
  }
  const now = trail.length ? trail[trail.length - 1][1] : null;
  return {date: X.t[e], entry: p, stop, trail, now, line: now == null ? stop : Math.max(stop, now), out, last: X.c[X.c.length - 1]};
}
const dm = s => s.split('-').reverse().join('/');
const pct = x => (x > 0 ? '+' : x < 0 ? '−' : '') + Math.abs(x * 100).toFixed(1) + '%';
const esc_ = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;');
function planInit(A) {
  const el = A.cell.querySelector('.plan'), Q = A.C.plan;
  if (!Q || !Q.px) { el.innerHTML = '<div class="pa"><b>ยังทำแผนไม่ได้</b>ประวัติราคาไม่พอสำหรับกฎของระบบ (ต้องมีราว 1 ปีขึ้นไป)</div>'; A.plan = {on() {}, off() {}}; return; }
  const X = Q.px, li = a => '<ul>' + a.map(s => `<li>${esc_(s)}</li>`).join('') + '</ul>';
  el.innerHTML = `<div class="pa ${Q.act}"><span>แผนตามกฎของระบบ · ${Q.asof}${Q.partial ? ' (ตลาดยังไม่ปิด)' : ''}</span><b>${esc_(Q.head)}</b>${esc_(Q.why)}</div>
    <h4>ถ้ายังไม่มีหุ้น</h4>${li(Q.new)}
    <h4>ถ้ามีหุ้นอยู่แล้ว</h4>
    <div class="pf"><label>ราคาซื้อ<input class="pp" type="number" min="0" step="any" inputmode="decimal" placeholder="ราคาเปิดวันนั้น"></label>
    <label>วันที่ซื้อ<input class="pd" type="date" min="${X.t[0]}" max="${X.t[X.t.length - 1]}"></label></div>
    <div class="px"></div><button class="pr" type="button">ล้างค่าที่กรอก</button>
    <h4>เหตุผล</h4>${li(Q.facts.concat(Q.last ? [Q.last] : []))}
    <div class="pn">ผลตามกฎของระบบ ไม่ใช่คำแนะนำการลงทุน · ราคาซื้อที่กรอกเก็บไว้ในแท็บ ❤️ หุ้นที่ชอบ ของเบราว์เซอร์เครื่องนี้เท่านั้น</div>`;
  const pp = el.querySelector('.pp'), pd = el.querySelector('.pd'), box = el.querySelector('.px'), rst = el.querySelector('.pr');
  const times = new Set(A.C.candles.map(x => x.time));
  let L = null, active = false;
  function draw(r) {
    if (!active) return;
    if (!L) { const o = {lineWidth: 2, priceLineVisible: false, lastValueVisible: true, crosshairMarkerVisible: false};
      L = [A.chart.addLineSeries({...o, color: '#d62728', lineStyle: 2, title: 'Stop'}), A.chart.addLineSeries({...o, color: '#ff7f0e', title: 'Trailing'})]; }
    const tr = r ? r.trail.filter(x => times.has(x[0])) : [];
    L[0].setData(tr.map(x => ({time: x[0], value: r.stop}))); L[1].setData(tr.map(x => ({time: x[0], value: x[1]})));
    const m = (A.C.marks || []).slice();
    if (r && times.has(r.date)) m.push({time: r.date, position: 'belowBar', color: '#1565c0', shape: 'arrowUp', text: 'ซื้อ ' + f(r.entry)});
    if (r && r.out && r.out.date && times.has(r.out.date)) m.push({time: r.out.date, position: 'aboveBar', color: '#d62728', shape: 'arrowDown', text: 'ขาย ' + f(r.out.price)});
    A.main.setMarkers(m.sort((a, b) => a.time < b.time ? -1 : a.time > b.time ? 1 : 0));
  }
  function calc() {
    const mine = pp.value !== '' || pd.value !== (Q.entry || '');
    rst.style.display = mine ? '' : 'none';
    const okDate = pd.value && pd.value >= X.t[0];
    const r = okDate ? x7(X, pd.value, +pp.value) : null;
    if (!r) { box.innerHTML = `<div class="ps">${pd.value ? 'วันที่ซื้ออยู่นอกช่วงราคาที่มี (' + dm(X.t[0]) + ' ถึง ' + dm(X.t[X.t.length - 1]) + ')' : 'ระบบไม่ได้ถือหุ้นนี้อยู่ · ใส่วันที่ซื้อของคุณเพื่อดูเส้นขาย'}</div>`; draw(null); return; }
    const cur = r.last / r.entry - 1, gap = r.last / r.line - 1; let cls, msg;
    if (r.out && r.out.date) { cls = 'out'; msg = `<b>ขาย</b> · ตามกฎต้องขายไปแล้วเมื่อ ${dm(r.out.date)} ที่ ${f(r.out.price)} (${pct(r.out.price / r.entry - 1)}) เพราะ${r.out.why}`; }
    else if (r.out) { cls = 'out'; msg = `<b>ขาย</b> · ${Q.partial ? 'ถ้าปิดตลาดแล้วยังต่ำกว่าเส้น ให้' : ''}ขายที่ราคาเปิดวันทำการถัดไป · ตอนนี้ ${pct(cur)}`; }
    else { cls = gap * 100 <= NEAR ? 'near' : 'ok'; msg = `<b>${cls === 'near' ? 'ถือแบบระวัง' : 'ถือต่อ'}</b> · ตอนนี้ ${pct(cur)} · ราคาลงอีก ${((1 - r.line / r.last) * 100).toFixed(1)}% ถึงเส้นขาย`; }
    box.innerHTML = `<div class="ps ${cls}">${msg}</div><div class="pm">
      <div>ราคาซื้อ<b>${f(r.entry)}</b><i>${dm(r.date)}${mine ? '' : ' · ไม้ของระบบ'}</i></div>
      <div>เส้นขายที่ใช้จริง<b>${f(r.line)}</b><i>ค่าที่สูงกว่าของสองเส้น</i></div>
      <div>เส้น Stop −8%<b>${f(r.stop)}</b><i>ขายทันทีถ้าราคาแตะ</i></div>
      <div>เส้น Trailing<b>${r.now == null ? '-' : f(r.now)}</b><i>ปิดต่ำกว่า = ขายเปิดวันถัดไป</i></div></div>`;
    draw(r);
  }
  // ราคาซื้อ/วันที่ซื้อเก็บในรายการหุ้นที่ชอบ (favorites.py) ใช้ร่วมกับแท็บ ❤️
  let tm = 0;
  const load = () => { const x = favRead()[A.C.sym] || {}; pd.value = x.bd || (x.b ? '' : Q.entry || ''); pp.value = x.b || ''; calc(); };
  const save = () => { if (!tm) return; clearTimeout(tm); tm = 0; const m = pp.value !== '' || pd.value !== (Q.entry || ''), x = favRead()[A.C.sym];
    if (m || (x && (x.b || x.bd))) favSet(A, {b: m ? +pp.value || null : null, bd: m ? pd.value : ''}); };
  const edit = () => { calc(); clearTimeout(tm); tm = setTimeout(save, 900); };
  pp.oninput = edit; pd.onchange = edit; pp.onblur = save; pd.onblur = save; window.addEventListener('pagehide', save);
  rst.onclick = () => { pp.value = ''; pd.value = Q.entry || ''; edit(); save(); };
  A.buySync = () => { if (!tm && document.activeElement !== pp && document.activeElement !== pd) load(); };
  load();
  A.plan = {on() { active = true; calc(); }, off() { active = false; if (L) { L.forEach(s => A.chart.removeSeries(s)); L = null; } A.main.setMarkers(A.C.marks || []); }};
}
"""
