"""แท็บเปรียบเทียบกราฟ 2 โหมด
1) ซ้อนกัน: หลายสินทรัพย์ในกราฟเดียว เริ่ม = 100 ณ วันที่เลือก + ตารางสรุป (ผลตอบแทน / ร่วงหนักสุด / ผันผวน / สหสัมพันธ์)
2) แยกกราฟ (กดเต็มจอ = มีแผนซื้อ/ถือ/ขายรายตัว ดู trade_plan.py): แท่งเทียนได้ถึง 100 ตัว แบ่งหน้าละ 12 กราฟ (โหลดราคาเฉพาะหน้าที่เปิด) · กราฟในหน้าเดียวกันซิงก์กันได้
"""
import datetime as dt
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from tv_chart import LW_JS, MA_COLORS, MARKERS, DEFAULT_MARKERS, FS_JS, _theme, signal_events, wm_text

# ช่วงเวลาของแท็บนี้ (รายวันทั้งหมด เพื่อให้เทียบรายวันและคิดตัวเลขสรุปได้)
CMP_PERIODS = {"3 เดือน": "3mo", "6 เดือน": "6mo", "YTD": "ytd", "1 ปี": "1y", "2 ปี": "2y", "5 ปี": "5y", "10 ปี": "10y"}
GRID_MAX, OVERLAY_MAX, PAGE_SIZE = 100, 8, 12  # แยกกราฟเลือกได้สูงสุด / ซ้อนกันได้สูงสุด / กราฟต่อหน้า


def _naive(df: pd.DataFrame) -> pd.DataFrame:
    """ตัด timezone และเวลาออก ให้วันที่ของต่างตลาด (ไทย/สหรัฐฯ) ต่อกันได้"""
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df = df.copy()
    df.index = idx.normalize()
    return df[~df.index.duplicated(keep="last")]


@st.cache_data(ttl=1800, show_spinner=False)
def _verdicts() -> dict:
    """ผลอ่านสัญญาณล่าสุดของหุ้นที่มีผลคำนวณล่วงหน้า (SET100 / S&P 500 / US Sector / รายชื่อของฉัน)"""
    try:
        import set_signals as S
    except Exception:
        return {}
    out = {}
    for m in ("TH", "US", "SEC", "MY"):
        try:
            t, _ = S.load_cache(m)
        except Exception:
            t = None
        if t is not None:
            for y, v in zip(t["yahoo"], t["verdict"]):
                out.setdefault(y, S.VERDICT_ICON.get(v, v))
    return out


# ======================= โหมด 1: ซ้อนกัน =======================
def _corr_css(v) -> str:
    """สีพื้นตามค่าสหสัมพันธ์: แดง = ไปทางเดียวกัน · น้ำเงิน = สวนทาง (ไม่ต้องใช้ matplotlib)"""
    if pd.isna(v):
        return ""
    a = min(abs(float(v)), 1) * 0.55
    return f"background-color: rgba(214,39,40,{a:.2f})" if v > 0 else f"background-color: rgba(31,119,180,{a:.2f})"


def _stats(px: pd.DataFrame) -> pd.DataFrame:
    """px = ราคาปิดของแต่ละตัว (คอลัมน์) ตั้งแต่วันเริ่ม"""
    rows = {}
    for s in px.columns:
        x = px[s].dropna()
        if len(x) < 2:
            continue
        r = x.pct_change().dropna()
        days = max((x.index[-1] - x.index[0]).days, 1)
        tot = x.iloc[-1] / x.iloc[0] - 1
        rows[s] = {"ผลตอบแทน": tot,
                   "ต่อปี (CAGR)": (1 + tot) ** (365.25 / days) - 1 if days >= 180 else np.nan,
                   "ร่วงหนักสุดจากยอด": (x / x.cummax() - 1).min(),
                   "ผันผวนต่อปี": r.std() * np.sqrt(252)}
    return pd.DataFrame(rows).T


def _overlay(data: dict, labels: dict):
    closes = pd.DataFrame({s: d["Close"] for s, d in data.items()}).sort_index()
    first, last = closes.index[0].date(), closes.index[-1].date()
    c1, c2 = st.columns([1, 2])
    start = c1.date_input("เริ่มนับจากวันที่ (= 100)", value=first, min_value=first, max_value=last, key="cmp_start",
                          help="เช่น วันที่เกิดสัญญาณซื้อ เพื่อดูว่าตั้งแต่วันนั้นตัวไหนวิ่งดีกว่ากัน")
    log_y = c2.toggle("สเกล log (ช่วงยาว ๆ เห็นสัดส่วนการขึ้นลงชัดกว่า)", key="cmp_log")
    px = closes[closes.index >= pd.Timestamp(start)].ffill()
    px = px.dropna(axis=1, how="all")
    if px.empty or len(px) < 2:
        st.info("ช่วงที่เลือกสั้นเกินไป")
        return
    norm = px.div(px.bfill().iloc[0]) * 100
    fig = go.Figure()
    for s in norm.columns:
        fig.add_trace(go.Scatter(x=norm.index, y=norm[s], name=labels.get(s, s), mode="lines",
                                 hovertemplate="%{y:.1f}"))
    fig.add_hline(y=100, line_dash="dot", line_color="gray")
    fig.update_layout(height=520, hovermode="x unified", margin=dict(l=10, r=10, t=30, b=10),
                      yaxis_title=f"ดัชนี (เริ่ม {start:%d/%m/%Y} = 100)", legend=dict(orientation="h", y=1.07),
                      yaxis_type="log" if log_y else "linear")
    st.plotly_chart(fig, width="stretch")

    stt = _stats(px)
    if len(stt):
        stt = stt.sort_values("ผลตอบแทน", ascending=False)
        stt.index = [labels.get(s, s) for s in stt.index]
        st.markdown(f"**สรุปตั้งแต่ {start:%d/%m/%Y} ถึง {px.index[-1]:%d/%m/%Y}**")
        st.dataframe(stt.style.format("{:+.1%}", na_rep="–"), width="stretch")
        st.caption("ผลตอบแทนจากราคา (ไม่รวมปันผล) · ต่อปี (CAGR) แสดงเมื่อช่วงยาว ≥ 6 เดือน · ร่วงหนักสุดจากยอด = "
                   "ลดลงจากจุดสูงสุดก่อนหน้ามากที่สุดในช่วงนี้ · ผันผวนต่อปี = ส่วนเบี่ยงเบนของผลตอบแทนรายวัน × √252")
    if px.shape[1] >= 2:
        # สหสัมพันธ์ของผลตอบแทนรายวัน (ต่างตลาดวันหยุดไม่ตรงกัน -> ใช้เฉพาะวันที่มีราคาทั้งคู่)
        rets = closes[closes.index >= pd.Timestamp(start)][px.columns].pct_change(fill_method=None)
        corr = rets.corr(min_periods=20)
        corr.index = corr.columns = [labels.get(s, s) for s in corr.columns]
        with st.expander("🔗 สหสัมพันธ์ของผลตอบแทนรายวัน (1 = ขึ้นลงพร้อมกัน · 0 = ไม่เกี่ยวกัน · −1 = สวนทางกัน)"):
            st.dataframe(corr.style.format("{:.2f}", na_rep="–").map(_corr_css), width="stretch")


# ======================= โหมด 2: แยกกราฟ (ซิงก์กัน) =======================
def _marks(sym: str, df: pd.DataFrame, keys: list, px: pd.DataFrame = None) -> list:
    """จุดสัญญาณบนกราฟ (กฎชุดเดียวกับแท็บสัญญาณเทคนิค) · หุ้นที่ประวัติราคาไม่พอจะไม่มีจุด"""
    if not keys:
        return []
    try:
        ev = signal_events(sym, start=df.index[0], end=df.index[-1], _px=px)
    except Exception:
        return []
    out, tset = [], set(df.index.strftime("%Y-%m-%d"))
    for d, k in zip(ev["date"], ev["key"]):
        t = pd.Timestamp(d).strftime("%Y-%m-%d")
        if k in keys and t in tset:
            _, pos, col, shape, txt = MARKERS[k]
            out.append({"time": t, "position": pos, "color": col, "shape": shape, "text": txt})
    return sorted(out, key=lambda m: m["time"])


def _grid(data: dict, labels: dict, sync: bool, keys: list = None, px: dict = None):
    from set_signals import VERDICT_ICON
    from favorites import FAV_CSS, FAV_JS
    from trade_plan import PLAN_CSS, PLAN_JS, is_partial, trade_plan
    info = st.session_state.get("cmp_info", {})  # {หุ้น: (ผลอ่านตอนดึง, จำนวนวัน, ไอคอนกลุ่ม)}
    verdicts = _verdicts()
    plans = {}
    for s in data:
        x = (px or {}).get(s)
        try:
            plans[s] = trade_plan(s, f"{x.index[-1]:%Y-%m-%d}", float(x["Close"].iloc[-1]), is_partial(s, x.index[-1]), _px=x) if x is not None else {}
        except Exception:
            plans[s] = {}

    def verdict_text(s):
        """ผลอ่านจากแท่งล่าสุดที่เห็นบนกราฟ · ถ้าไม่ตรงกับตอนดึงรายชื่อ (ราคาปิดวันก่อน) บอกทั้งสองค่า"""
        v0, _, icons = info.get(s, (None, 0, ""))
        p = plans[s]
        if not p:
            return (VERDICT_ICON.get(v0, "") if v0 else verdicts.get(s, "")) + icons
        t = VERDICT_ICON.get(p["verdict"], p["verdict"]) + (f" {p['days']} วัน" if p["days"] else "")
        return t + (f" (ตอนดึง: {v0})" if v0 and v0 != p["verdict"] else "") + icons
    r4 = lambda x: None if pd.isna(x) else round(float(x), 4)
    charts = []
    for s, df in data.items():
        df = df.dropna(subset=["Close"])
        if df.empty:
            continue
        times = [t.strftime("%Y-%m-%d") for t in df.index]
        o, h, l, c = (df[k].to_numpy() for k in ("Open", "High", "Low", "Close"))
        v = df["Volume"].fillna(0).to_numpy() if "Volume" in df else np.zeros(len(df))
        cl = pd.Series(c, index=df.index)
        if (px or {}).get(s) is not None:  # EMA จากประวัติเต็ม (ไม่ใช่แค่ช่วงที่แสดง) ให้ตรงกับแท็บสัญญาณและแผนรายตัว
            full = _naive(px[s])["Close"].dropna()
            cl = full if df.index.isin(full.index).all() else cl
        lines = []
        for n, col in zip((10, 50, 200), MA_COLORS):
            if len(cl) >= n:
                m = cl.ewm(span=n, adjust=False).mean().reindex(df.index)
                lines.append({"name": f"EMA{n}", "color": col,
                              "data": [{"time": t, "value": r4(x)} for t, x in zip(times, m)]})
        chg = c[-1] / c[0] - 1 if c[0] else np.nan
        charts.append({
            "sym": s, "wm": wm_text(s), "title": labels.get(s, s), "last": r4(c[-1]), "chg": None if pd.isna(chg) else round(float(chg), 4),
            "verdict": verdict_text(s), "plan": plans[s],
            "candles": [{"time": t, "open": r4(o[i]), "high": r4(h[i]), "low": r4(l[i]), "close": r4(c[i])}
                        for i, t in enumerate(times)],
            "vols": [{"time": t, "value": float(v[i] or 0),
                      "color": "rgba(38,166,154,.45)" if c[i] >= o[i] else "rgba(239,83,80,.45)"} for i, t in enumerate(times)],
            "lines": lines,
            "marks": _marks(s, df, keys, (px or {}).get(s)),
        })
    if not charts:
        st.warning("ไม่มีข้อมูลกราฟ")
        return
    bg, fg, grid = _theme()
    FS_JS_BG = FS_JS.replace("__BG__", bg)
    n = len(charts)
    H = 420 if n <= 2 else (340 if n <= 4 else 300)
    payload = json.dumps({"charts": charts, "sync": sync, "bg": bg, "fg": fg, "grid": grid, "h": H})
    rows = (n + 1) // 2
    html = f"""
<style>html,body{{margin:0;background:{bg};font-family:sans-serif;color:{fg}}}
#g{{display:grid;grid-template-columns:repeat({1 if n == 1 else 2},minmax(0,1fr));gap:10px}}
#g.one{{grid-template-columns:minmax(0,1fr)}}
.cell{{border:1px solid rgba(128,128,128,.25);border-radius:8px;padding:6px 6px 2px}}
.hd{{display:flex;flex-wrap:wrap;align-items:baseline;gap:4px 10px;font-size:13px;margin:0 2px 2px}}
.hd b{{font-size:14px}} .up{{color:#26a69a}} .dn{{color:#ef5350}} .vd{{font-size:12px;opacity:.9}}
.lg{{font-size:11px;opacity:.85;min-height:15px;margin:0 2px 2px}}
.fsb{{margin-left:auto;font-size:12px;padding:1px 8px;border-radius:6px;cursor:pointer;border:1px solid rgba(128,128,128,.45);
      background:{bg};color:{fg};opacity:.8}} .fsb:hover{{opacity:1}}
body.full .cell{{border:0;padding:4px 8px 0}}
{PLAN_CSS}{FAV_CSS}</style>
<div id="g"></div>
<script src="{LW_JS}"></script>
<script>
const P = {payload};
const G = document.getElementById('g');
const small = () => {{ try {{ return window.parent.innerWidth <= 700; }} catch (e) {{ return window.innerWidth <= 700; }} }};
const f = x => x == null ? '-' : (Math.abs(x) >= 1000 ? x.toLocaleString(undefined, {{maximumFractionDigits: 2}}) : (+x).toFixed(2));
const items = P.charts.map(C => {{
  const cell = document.createElement('div'); cell.className = 'cell';
  const pc = C.chg == null ? '' : `<span class="${{C.chg >= 0 ? 'up' : 'dn'}}">${{C.chg >= 0 ? '+' : ''}}${{(C.chg * 100).toFixed(1)}}% ในช่วงนี้</span>`;
  cell.innerHTML = `<div class="hd"><button class="hb" type="button">🤍</button><b>${{C.title}}</b><span class="nb"></span><span>${{f(C.last)}}</span>${{pc}}<span class="vd">${{C.verdict}}</span>${{C.plan && C.plan.head ? `<span class="chip ${{C.plan.act}}">แผน: ${{C.plan.head}}${{C.plan.line ? ' · เส้นขาย ' + f(C.plan.line) : ''}}</span>` : ''}}<button class="fsb" title="ขยายกราฟนี้เต็มจอ พร้อมแผนซื้อ/ถือ/ขาย (กด Esc เพื่อออก)">⛶ เต็มจอ + แผน</button></div>
                    <div class="lg"></div><div class="ch"></div><div class="plan"></div>`;
  G.appendChild(cell);
  const el = cell.querySelector('.ch'), lg = cell.querySelector('.lg');
  const chart = LightweightCharts.createChart(el, {{
    height: P.h, width: el.clientWidth || 450,
    layout: {{ background: {{ type: 'solid', color: P.bg }}, textColor: P.fg }},
    grid: {{ vertLines: {{ color: P.grid }}, horzLines: {{ color: P.grid }} }},
    rightPriceScale: {{ borderVisible: false }}, timeScale: {{ borderVisible: false, rightOffset: 3 }},
    crosshair: {{ mode: 0 }},
    watermark: {{ visible: !!C.wm, text: C.wm || '', fontSize: 52, fontStyle: 'bold',
                 color: P.bg === '#ffffff' ? 'rgba(0,0,0,0.08)' : 'rgba(255,255,255,0.09)',
                 horzAlign: 'center', vertAlign: 'center' }},
  }});
  const main = chart.addCandlestickSeries({{ upColor: '#26a69a', downColor: '#ef5350', borderVisible: false,
                                            wickUpColor: '#26a69a', wickDownColor: '#ef5350' }});
  main.setData(C.candles);
  if (C.marks && C.marks.length) main.setMarkers(C.marks);
  main.priceScale().applyOptions({{ scaleMargins: {{ top: 0.08, bottom: 0.22 }} }});
  const vol = chart.addHistogramSeries({{ priceFormat: {{ type: 'volume' }}, priceScaleId: '' }});
  vol.priceScale().applyOptions({{ scaleMargins: {{ top: 0.82, bottom: 0 }} }});
  vol.setData(C.vols);
  const ls = C.lines.map(L => {{
    const s = chart.addLineSeries({{ color: L.color, lineWidth: 1, priceLineVisible: false, lastValueVisible: false,
                                     crosshairMarkerVisible: false }});
    s.setData(L.data); return [L, s];
  }});
  const byTime = new Map(C.candles.map(x => [x.time, x]));
  const idxOf = new Map(C.candles.map((x, i) => [x.time, i]));
  const show = (t) => {{
    const x = (t && byTime.get(t)) || C.candles[C.candles.length - 1];
    let s = `${{x.time}} · เปิด ${{f(x.open)}} สูง ${{f(x.high)}} ต่ำ ${{f(x.low)}} ปิด <b class="${{x.close >= x.open ? 'up' : 'dn'}}">${{f(x.close)}}</b>`;
    const i = idxOf.get(x.time), pv = i > 0 ? C.candles[i - 1].close : null;  // เทียบราคาปิดแท่งก่อนหน้า
    if (pv) {{ const ch = x.close - pv; s += ` <b class="${{ch >= 0 ? 'up' : 'dn'}}">${{ch > 0 ? '+' : ''}}${{f(ch)}} (${{ch > 0 ? '+' : ''}}${{(ch / pv * 100).toFixed(2)}}%)</b>`; }}
    ls.forEach(([L]) => {{ const p = L.data.find(d => d.time === x.time); if (p) s += ` <span style="color:${{L.color}}">${{L.name}} ${{f(p.value)}}</span>`; }});
    lg.innerHTML = s;
  }};
  show(null);
  return {{ C, cell, el, chart, main, show, byTime, btn: cell.querySelector('.fsb') }};
}});
// ---- ซิงก์: ช่วงเวลาที่มองเห็น (ตามวันที่ ไม่ใช่ลำดับแท่ง เพราะวันหยุดต่างตลาดไม่ตรงกัน) + เส้นชี้วันที่ ----
let busy = false;
items.forEach((A, i) => {{
  A.chart.subscribeCrosshairMove(p => {{
    const t = p && p.time ? p.time : null;
    A.show(t);
    if (!P.sync || busy) return;
    busy = true;
    items.forEach((B, j) => {{
      if (j === i) return;
      const x = t ? B.byTime.get(t) : null;
      if (x) {{ B.chart.setCrosshairPosition(x.close, t, B.main); B.show(t); }}
      else {{ B.chart.clearCrosshairPosition(); B.show(null); }}
    }});
    busy = false;
  }});
  A.chart.timeScale().subscribeVisibleTimeRangeChange(r => {{
    if (!P.sync || busy || !r) return;
    busy = true;
    items.forEach((B, j) => {{ if (j !== i) try {{ B.chart.timeScale().setVisibleRange(r); }} catch (e) {{}} }});
    busy = false;
  }});
}});
items.forEach(A => A.chart.timeScale().fitContent());
{PLAN_JS}
{FAV_JS}
items.forEach(planInit);
items.forEach(favInit);
// ---- เต็มจอทีละกราฟ: ใช้ Fullscreen API ถ้าได้ ไม่งั้นขยายกรอบให้เต็มหน้า (iPhone) · ซ่อนกราฟอื่นระหว่างนั้น ----
{FS_JS_BG}
let fullIdx = -1;
function setFull(i) {{
  if (fullIdx >= 0 && fullIdx !== i) items[fullIdx].plan.off();
  fullIdx = i;
  document.body.classList.toggle('full', i >= 0);
  items.forEach((A, j) => {{
    A.cell.style.display = (i < 0 || i === j) ? '' : 'none';
    A.btn.textContent = i === j ? '✕ ออกจากเต็มจอ' : '⛶ เต็มจอ + แผน';
  }});
  layout();
  if (i >= 0) {{ items[i].plan.on(); items[i].chart.timeScale().fitContent(); }}
}}
items.forEach((A, i) => {{
  A.btn.onclick = async () => {{
    const wasFull = FS.isFull();
    await FS.toggle();
    setTimeout(() => setFull(FS.isFull() && !wasFull ? i : -1), 250);
  }};
}});
const onFsChange = () => setTimeout(() => {{ if (fullIdx >= 0 && !FS.isFull()) setFull(-1); }}, 100);
document.addEventListener('fullscreenchange', onFsChange);
document.addEventListener('webkitfullscreenchange', onFsChange);
try {{ window.parent.document.addEventListener('fullscreenchange', onFsChange);
      window.parent.document.addEventListener('webkitfullscreenchange', onFsChange); }} catch (e) {{}}
function layout() {{
  const wide_ = fullIdx >= 0 && window.innerWidth >= 900;  // จอกว้าง: แผนอยู่ข้างกราฟ · จอแคบ: แผนอยู่ใต้กราฟ
  document.body.classList.toggle('wide', wide_);
  if (fullIdx >= 0) {{  // เต็มจอ: กราฟเดียวสูงเต็มหน้าจอ
    G.classList.add('one'); G.style.gridTemplateColumns = '';
    const A = items[fullIdx], top = A.el.getBoundingClientRect().top;
    // ใช้ความสูงของหน้าจอที่มองเห็นจริง (บางเบราว์เซอร์ให้กรอบสูงเกินจอเล็กน้อย)
    let vh = window.innerHeight; try {{ if (!document.fullscreenElement) vh = Math.min(vh, window.parent.innerHeight); }} catch (e) {{}}
    A.chart.applyOptions({{ width: A.el.clientWidth, height: wide_ ? Math.max(260, vh - top - 8) : Math.max(260, Math.round(vh * 0.55)) }});
    return;
  }}
  const one = small() || items.length === 1;
  G.classList.toggle('one', one);
  let wide = 0; try {{ wide = window.parent.innerWidth; }} catch (e) {{ wide = window.innerWidth; }}
  G.style.gridTemplateColumns = one ? '' : `repeat(${{items.length >= 5 && wide >= 1400 ? 3 : 2}},minmax(0,1fr))`;
  const h = small() ? 260 : P.h;
  items.forEach(A => A.chart.applyOptions({{ width: A.el.clientWidth, height: h }}));
  if (window.frameElement && !FS.isFull()) {{ const _f = window.frameElement, _p = _f.parentElement; _f.style.height = (document.body.scrollHeight + 4) + 'px'; if (_p && _p.classList.contains('stElementContainer')) {{ _p.style.height = (document.body.scrollHeight + 4) + 'px'; _p.style.flexBasis = (document.body.scrollHeight + 4) + 'px'; }} }}
}}
layout();
setTimeout(layout, 60);
window.addEventListener('resize', () => setTimeout(() => {{ if (fullIdx >= 0 && !FS.isFull()) setFull(-1); else layout(); }}, 50));
try {{ window.parent.addEventListener('resize', () => setTimeout(layout, 80)); }} catch (e) {{}}
</script>"""
    st.iframe(html, height=rows * (H + 50) + 10)


# ======================= ดึงรายชื่อจากแท็บสัญญาณเทคนิค =======================
NB_SOURCES = {"SET100": "TH", "S&P 500": "US", "Nasdaq-100": "NDX", "รายชื่อของฉัน": "MY", "US Sector": "SEC"}


def _load_groups(universes: dict):
    """callback ปุ่มดึงรายชื่อ: ตั้งค่ารายชื่อก่อนวาดช่องเลือก (กฎ/ลำดับเดียวกับแผงหุ้นเด่นในแท็บสัญญาณ)"""
    import set_signals as S
    ss = st.session_state  # อ่านค่าที่เลือกล่าสุดจาก session (กดเร็วกว่าหน้าจอวาดใหม่ก็ยังได้ชุดที่ถูก)
    src, with_index = ss["cmp_src"], ss["cmp_with_idx"]
    m = NB_SOURCES[src]
    keys = [k for k in S.PULL_GROUPS if k in ss.get("cmp_groups", [])]
    if not keys:
        ss["cmp_msg"] = ("info", "เลือกกลุ่มหุ้นอย่างน้อย 1 กลุ่มก่อนดึงรายชื่อ")
        return
    try:
        with st.spinner("กำลังดึงรายชื่อ ..."):
            df, cnt = S.groups_now(m, keys, universes)
    except Exception as e:
        ss["cmp_msg"] = ("warn", f"ดึงรายชื่อไม่สำเร็จ ({type(e).__name__})")
        return
    if df.empty:
        ss["cmp_msg"] = ("info", f"ตอนนี้ไม่มีหุ้นใน {src} ที่อยู่ในกลุ่มที่เลือก")
        return
    idx = S.NB_INDEX["US" if m == "NDX" else m] if with_index else None
    ys = [y for y in df["yahoo"] if y != idx]
    ss["cmp_picks"] = (([idx] if idx else []) + ys)[:GRID_MAX]
    ss["cmp_page"] = 0
    icon = {k: v.split(" ")[0] for k, v in S.PULL_GROUPS.items()}
    ss["cmp_info"] = {y: (v, d, "".join(f" {icon[k]}" for k in tg if k not in ("buy", "buyall", "all")))
                      for y, v, d, tg in zip(df["yahoo"], df["verdict"], df["days"], df["tags"])}
    n_in = len(ss["cmp_picks"]) - (1 if idx else 0)
    msg = (f"{src} · ข้อมูลถึง {df['date'].max():%d/%m/%Y} · " + " · ".join(f"{S.PULL_GROUPS[k]} {n} ตัว" for k, n in cnt.items())
           + (f" · รวมไม่ซ้ำ {len(ys)} ตัว" if len(keys) > 1 else ""))
    if n_in < len(ys):
        msg += f" · ใส่ได้ {n_in} ตัวแรก (สูงสุด {GRID_MAX} ช่อง)"
    ss["cmp_msg"] = ("ok", msg)


def _pager(n: int, pos: str):
    """ปุ่มเปลี่ยนหน้า (บนและล่างกราฟ) · กดจากด้านล่างจะเลื่อนกลับขึ้นไปบนสุดของกราฟ"""
    ss = st.session_state
    pages = -(-n // PAGE_SIZE)
    pg = ss["cmp_page"]

    def go(p):
        ss["cmp_page"] = p
        ss["cmp_scroll"] = pos == "b"

    with st.container(horizontal=True, vertical_alignment="center", gap="small", key=f"cmp_pager_{pos}"):
        st.button("◀ ก่อนหน้า", key=f"cmp_prev_{pos}", disabled=pg == 0, on_click=go, args=(pg - 1,))
        st.button("ถัดไป ▶", key=f"cmp_next_{pos}", disabled=pg >= pages - 1, on_click=go, args=(pg + 1,))
        st.markdown(f"หน้า **{pg + 1} / {pages}** · ตัวที่ {pg * PAGE_SIZE + 1}–{min(n, (pg + 1) * PAGE_SIZE)} จาก {n}", width="content")


# ======================= หน้าแท็บ =======================
def render_compare_tab(all_syms: list, default: list, names: dict, get_history, universes: dict = None):
    """universes = {"TH": (หุ้น SET100), "US": (หุ้น S&P 500), "NDX": (หุ้น Nasdaq-100)} ชุดเดียวกับแท็บสัญญาณ -> ใช้ราคา/ผลคำนวณที่แคชไว้ร่วมกัน"""
    ss = st.session_state
    bar = st.container(horizontal=True, gap="medium")  # ปุ่มเรียงต่อกัน ล้นแล้วขึ้นบรรทัดใหม่เอง (มือถือ)
    mode = bar.segmented_control("รูปแบบ", ["📈 ซ้อนกัน", "▦ แยกกราฟ"], default="📈 ซ้อนกัน", key="cmp_mode",
                                label_visibility="collapsed") or "📈 ซ้อนกัน"
    plab = bar.segmented_control("ช่วงเวลา", list(CMP_PERIODS), default="1 ปี", key="cmp_period",
                                label_visibility="collapsed") or "1 ปี"
    grid = mode.startswith("▦")
    if "cmp_picks" not in ss:
        ss["cmp_picks"] = [s for s in default if s in all_syms][:4]
    from set_signals import PULL_GROUPS, _scroll_hook, load_many
    with st.container(horizontal=True, vertical_alignment="bottom", gap="small"):
        st.selectbox("📥 ดึงรายชื่อหุ้นจาก", list(NB_SOURCES), key="cmp_src", width=180)
        st.multiselect("กลุ่มหุ้น (เลือกได้หลายกลุ่ม)", list(PULL_GROUPS), default=["buy"], key="cmp_groups", width=460,
                       format_func=PULL_GROUPS.get, placeholder="เลือกกลุ่ม",
                       help="กฎและลำดับเดียวกับแผงหุ้นเด่นในแท็บสัญญาณเทคนิค · หุ้นที่อยู่หลายกลุ่มแสดงครั้งเดียว · "
                            "🟡 พักตัว = ต่ำกว่า EMA10 แต่ยังเหนือ EMA50/200 หรือทิศทาง ↗ ขึ้นแล้วย่อตัวโดยยังเหนือเส้น EMA ทั้งหมด · "
                            "Nasdaq-100: โมเมนตัม Top 20 นับเฉพาะใน Nasdaq-100")
        st.checkbox("ใส่ดัชนีตลาดไว้เทียบด้วย", value=not grid, key="cmp_with_idx",
                    help="SET100 เทียบกับ SET · ที่เหลือเทียบกับ S&P 500 (ใช้ 1 ช่อง)")
        st.button("ดึงรายชื่อ", key="cmp_load_nb", on_click=_load_groups, args=(universes or {},), type="primary")
    if "cmp_msg" in ss:
        kind, msg = ss.pop("cmp_msg")
        (st.success if kind == "ok" else st.warning if kind == "warn" else st.info)(msg)
    opts = list(dict.fromkeys(all_syms + list(ss.get("cmp_picks", []))))  # หุ้นในรายชื่อของฉันอาจไม่อยู่ในรายการหลัก
    picks = st.multiselect(f"เลือกสินทรัพย์ (แยกกราฟสูงสุด {GRID_MAX} ตัว · ซ้อนกันสูงสุด {OVERLAY_MAX} ตัว)",
                           opts, key="cmp_picks", max_selections=GRID_MAX,
                           format_func=lambda s: f"{s} — {names[s]}" if names.get(s) and names[s] != s else s)
    if not picks:
        st.info("เลือกสินทรัพย์อย่างน้อย 1 ตัว")
        return
    if grid:
        ss["cmp_page"] = min(ss.get("cmp_page", 0), (len(picks) - 1) // PAGE_SIZE)  # ลบหุ้นออกจนหน้าหาย -> ไปหน้าสุดท้าย
        use = picks[ss["cmp_page"] * PAGE_SIZE:][:PAGE_SIZE]
    else:
        use = picks[:OVERLAY_MAX]
        if len(picks) > OVERLAY_MAX:
            st.caption(f"โหมดซ้อนกันแสดง {OVERLAY_MAX} ตัวแรกจาก {len(picks)} ตัว · ดูครบทุกตัวได้ในโหมด ▦ แยกกราฟ")
    many = grid and len(picks) > PAGE_SIZE
    if many:
        st.markdown("<div id='cmp-chart' style='scroll-margin-top:70px'></div>", unsafe_allow_html=True)
        _pager(len(picks), "t")
    labels = {s: (s.replace(".BK", "") + (f" · {names[s]}" if names.get(s) and names[s] != s else "")) for s in use}
    data, miss, px = {}, [], {}
    with st.spinner("กำลังดึงราคา ..."):
        if grid:  # แยกกราฟ: ดึงทั้งหน้าเป็นชุดเดียว ใช้ทั้งวาดแท่งเทียนและคำนวณจุดสัญญาณ
            try:
                px = load_many(tuple(use), "5y")
            except Exception:
                px = {}
        today = pd.Timestamp.today().normalize()
        since = {"3mo": 3, "6mo": 6, "1y": 12, "2y": 24}.get(CMP_PERIODS[plab])
        since = pd.Timestamp(today.year, 1, 1) if plab == "YTD" else today - pd.DateOffset(months=since) if since else None
        for s in use:
            if since is not None and s in px and (px[s].index >= since).sum() >= 2:
                data[s] = _naive(px[s][px[s].index >= since])
                continue
            try:
                h = get_history(s, CMP_PERIODS[plab], "1d")
            except Exception:
                h = pd.DataFrame()
            if h is None or h.empty or len(h) < 2:
                miss.append(s)
            else:
                data[s] = _naive(h)
    if miss:
        st.caption(f"ไม่พบข้อมูล: {', '.join(miss)}")
    if not data:
        if many:
            _pager(len(picks), "b")
        return
    if grid:
        g1, g2 = st.columns([1, 2], vertical_alignment="bottom")
        sync = g1.toggle("🔗 ซิงก์กราฟ (ซูม/เลื่อน และเส้นชี้วันที่ไปพร้อมกัน)", value=True, key="cmp_sync")
        keys = g2.multiselect("ปักสัญญาณบนกราฟ (กฎชุดเดียวกับแท็บสัญญาณเทคนิค)", list(MARKERS), default=DEFAULT_MARKERS,
                              format_func=lambda k: MARKERS[k][0], key="cmp_marks")
        with st.spinner("กำลังคำนวณจุดสัญญาณ ..."):
            _grid(data, labels, sync, keys, px)
        if many:
            _pager(len(picks), "b")
            _scroll_hook("cmp-chart", ss.pop("cmp_scroll", False))
    else:
        _overlay(data, labels)
