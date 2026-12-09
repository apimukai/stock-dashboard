"""แท็บ 🌐 ความกว้างตลาด & RRG
1) ความกว้างตลาด (Breadth): กี่ % ของหุ้นในชุดอยู่เหนือเส้น EMA20 / EMA50 / EMA200 · ย้อนหลัง + แยกรายกลุ่มอุตสาหกรรม
2) RRG (Relative Rotation Graph แบบประมาณ): กลุ่มไหนแรงกว่าตลาดและกำลังหมุนไปทางไหน
   RS-Ratio = 100 × SMA10/SMA40 ของ (ราคา/ตัวเทียบ) รายสัปดาห์ · RS-Momentum = 100 × RS-Ratio เทียบเมื่อ 4 สัปดาห์ก่อน
ใช้ราคาชุดเดียวกับแท็บสัญญาณเทคนิค (files/price_cache + ราคา 5 วันล่าสุด) จึงเปิดได้เร็ว
"""
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import streamlit as st

import set_signals as S

BR_MARKETS = {"SET100": "TH", "S&P 500": "US", "US Sector": "SEC", "รายชื่อของฉัน": "MY"}
EMAS = (20, 50, 200)
QUAD = {"Leading": ("#2ca02c", "นำตลาด · แรงกว่าตลาดและกำลังแรงขึ้น"),
        "Weakening": ("#e6a700", "เริ่มชะลอ · ยังแรงกว่าตลาดแต่แรงลดลง"),
        "Lagging": ("#d62728", "ตามหลัง · อ่อนกว่าตลาดและยังแย่ลง"),
        "Improving": ("#1f77b4", "กำลังฟื้น · ยังอ่อนกว่าตลาดแต่ดีขึ้น")}


def _prices(market: str, syms: tuple) -> dict:
    """ราคาจากไฟล์ snapshot (ถ้ามีครบ) + 5 วันล่าสุด · ไม่มีไฟล์ -> load_prices แบบเดียวกับแท็บสัญญาณ"""
    try:
        snap = S._read_snap(S._snap_files())
    except Exception:
        snap = {}
    have = [s for s in syms if s in snap]
    if len(have) < 0.8 * len(syms):
        return S.load_prices(syms, S.period_of(market))
    try:
        rec, _ = S._prices_recent(tuple(have))
    except Exception:
        rec = {}
    out = {}
    for s in have:
        x, r = snap[s], rec.get(s)
        if r is not None and len(r):
            x = pd.concat([x[x.index < r.index[0]], r[x.columns.intersection(r.columns)]])
        out[s] = x
    return out


def _closes(px: dict) -> pd.DataFrame:
    c = pd.DataFrame({s: df["Close"] for s, df in px.items() if len(df)}).sort_index()
    return c[c.index.dayofweek < 5]


@st.cache_data(ttl=3600, show_spinner="กำลังคำนวณความกว้างตลาด ...")
def breadth(market: str, syms: tuple) -> tuple:
    """คืน (ประวัติ % เหนือ EMA รายวัน, ตารางรายตัววันล่าสุด)"""
    c = _closes(_prices(market, syms)).ffill(limit=3)
    hist, last = {}, {}
    for n in EMAS:
        e = c.ewm(span=n, adjust=False, min_periods=n).mean()
        above = (c > e).where(e.notna() & c.notna())
        hist[f"EMA{n}"] = above.mean(axis=1) * 100
        hist[f"n{n}"] = above.notna().sum(axis=1)
        last[f"EMA{n}"] = above.iloc[-1]
    h = pd.DataFrame(hist)
    h = h[h["n200"] >= 0.6 * len(syms)]  # ช่วงต้นที่ EMA200 ยังคำนวณไม่ได้ครบ ตัดทิ้ง
    t = pd.DataFrame(last)
    t["ราคา"] = c.iloc[-1]
    return h, t, c.index[-1]


def _zone(p: float) -> tuple:
    if p >= 70:
        return "แข็งแรงทั่วถึง", "green"
    if p >= 50:
        return "ค่อนข้างดี", "green"
    if p >= 30:
        return "อ่อน/ปนกัน", "orange"
    return "อ่อนแรงทั่วไป", "red"


def _breadth_section(universes: dict):
    st.markdown("#### 🌡️ ความกว้างของตลาด (Market Breadth)")
    st.caption("กี่ % ของหุ้นในชุดอยู่เหนือเส้นค่าเฉลี่ย · สูงแปลว่าขาขึ้นกระจายทั่วตลาด ไม่ใช่แค่ไม่กี่ตัวลากดัชนี · "
               "ต่ำกว่า 30% มักเป็นช่วงตลาดอ่อนแรงทั่วไป (บางครั้งใกล้จุดต่ำ) · สูงกว่า 70% ตลาดแข็งแรงทั่วถึง (บางครั้งร้อนแรงเกิน)")
    c1, c2 = st.columns([3, 2])
    name = c1.segmented_control("ชุดหุ้น", list(BR_MARKETS), default="SET100", key="br_mkt") or "SET100"
    yrs = c2.segmented_control("ช่วงกราฟ", ["6 เดือน", "1 ปี", "2 ปี"], default="1 ปี", key="br_len") or "1 ปี"
    market = BR_MARKETS[name]
    syms = tuple(S.load_list(market)["yahoo"]) if market in S.LIST_CSV else tuple(universes.get(market, ()))
    if not syms:
        st.info("ไม่มีรายชื่อหุ้นของชุดนี้")
        return
    h, t, asof = breadth(market, tuple(syms))
    if h.empty:
        st.info("ข้อมูลย้อนหลังไม่พอคำนวณ")
        return
    st.caption(f"{name} · {len(t)} ตัว · ราคาถึงวันที่ {asof:%d/%m/%Y} · ราคาปิด (ระหว่างวันใช้ราคาล่าสุด)")

    cols = st.columns(len(EMAS))
    for col, n in zip(cols, EMAS):
        s = h[f"EMA{n}"]
        now, prev = s.iloc[-1], s.iloc[-6] if len(s) > 5 else np.nan
        z, color = _zone(now)
        col.metric(f"% เหนือ EMA{n}", f"{now:.0f}%", None if np.isnan(prev) else f"{now - prev:+.0f} จุด (5 วัน)")
        col.markdown(f":{color}[{z}]")

    days = {"6 เดือน": 126, "1 ปี": 252, "2 ปี": 504}[yrs]
    hh = h.iloc[-days:]
    fig = go.Figure()
    for n, clr in zip(EMAS, ("#9467bd", "#1f77b4", "#ff7f0e")):
        fig.add_scatter(x=hh.index, y=hh[f"EMA{n}"], name=f"เหนือ EMA{n}", line=dict(color=clr, width=2 if n != 20 else 1),
                        opacity=1 if n != 20 else .55, hovertemplate="%{y:.0f}%")
    fig.add_hrect(y0=70, y1=100, fillcolor="green", opacity=.07, line_width=0)
    fig.add_hrect(y0=0, y1=30, fillcolor="red", opacity=.07, line_width=0)
    fig.add_hline(y=50, line_dash="dot", line_color="gray", opacity=.6)
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
                      yaxis=dict(range=[0, 100], ticksuffix="%"), legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, width="stretch", key="br_fig")

    # แยกรายกลุ่มอุตสาหกรรม
    sec = S.load_sectors(market)
    if len(sec) and market != "SEC":
        g = t.join(sec.set_index("yahoo")["sector"], how="left")
        g["sector"] = g["sector"].fillna("อื่นๆ").map(lambda x: S.SECTOR_TH.get(x, x))
        tab = g.groupby("sector").agg(n=("ราคา", "size"), **{f"EMA{n}": (f"EMA{n}", "mean") for n in EMAS})
        for n in EMAS:
            tab[f"EMA{n}"] = tab[f"EMA{n}"] * 100
        tab = tab.sort_values("EMA50", ascending=False).rename(
            columns={"n": "จำนวน", **{f"EMA{n}": f"% เหนือ EMA{n}" for n in EMAS}})
        tab.index.name = "กลุ่ม"

        def _c(v):
            if pd.isna(v):
                return ""
            a = min(abs(v - 50) / 50, 1) * .45
            return f"background-color: rgba({'44,160,44' if v >= 50 else '214,39,40'},{a:.2f})"
        with st.expander("แยกรายกลุ่มอุตสาหกรรม", expanded=True):
            pcols = [c for c in tab.columns if c.startswith("%")]
            st.dataframe(tab.style.map(_c, subset=pcols).format("{:.0f}%", subset=pcols),
                         width="stretch", height=min(36 * (len(tab) + 1) + 4, 460))


# ---------------- RRG ----------------
def _weekly(s: pd.Series) -> pd.Series:
    return s.dropna().resample("W-FRI").last().dropna()


def rrg_frame(prices: pd.DataFrame, bench: pd.Series) -> tuple:
    """prices = ราคารายวันของแต่ละตัว (คอลัมน์) · bench = ตัวเทียบ -> (RS-Ratio, RS-Momentum) รายสัปดาห์"""
    b = _weekly(bench)
    ratio, mom = {}, {}
    for c in prices:
        rs = (_weekly(prices[c]) / b).dropna()
        if len(rs) < 50:
            continue
        r = 100 * rs.rolling(10).mean() / rs.rolling(40).mean()
        ratio[c], mom[c] = r, 100 * r / r.shift(4)
    return pd.DataFrame(ratio).dropna(how="all"), pd.DataFrame(mom).dropna(how="all")


def _quad(r, m):
    if r >= 100:
        return "Leading" if m >= 100 else "Weakening"
    return "Improving" if m >= 100 else "Lagging"


def _eq_index(c: pd.DataFrame) -> pd.Series:
    """ดัชนีถัวเฉลี่ยเท่ากันทุกตัว จากผลตอบแทนรายวัน"""
    r = c.pct_change(fill_method=None).clip(-.3, .3)
    return (1 + r.mean(axis=1).fillna(0)).cumprod()


@st.cache_data(ttl=3600, show_spinner="กำลังคำนวณ RRG ...")
def rrg_data(kind: str, set_syms: tuple) -> tuple:
    """คืน (ราคารายวันของแต่ละกลุ่ม, ตัวเทียบ, ชื่อแสดง, ชื่อตัวเทียบ)"""
    if kind == "US":
        lst = S.load_list("SEC")
        syms = tuple(lst["yahoo"])
        px = S.load_prices(syms + ("^GSPC",), "5y")
        c = _closes(px)
        names = {r.yahoo: f"{r.yahoo} · {str(r.name).split('(')[-1].rstrip(')')}" for r in lst.itertuples()}
        bench = c.pop("^GSPC") if "^GSPC" in c else _eq_index(c)
        return c, bench, names, "S&P 500"
    px = _prices("TH", set_syms)
    c = _closes(px)
    sec = S.load_sectors("TH").set_index("yahoo")["sector"]
    groups = {}
    for name, members in sec.groupby(sec).groups.items():
        m = [s for s in members if s in c]
        if len(m) >= 2:
            groups[S.SECTOR_TH.get(name, name)] = _eq_index(c[m])
    g = pd.DataFrame(groups)
    return g, _eq_index(c), {k: k for k in g}, "SET100 (ถัวเฉลี่ยเท่ากันทุกตัว)"


def _rrg_section(universes: dict):
    st.markdown("#### 🔄 RRG: ใครกำลังนำ ใครกำลังตาม")
    st.caption("แกนนอน RS-Ratio > 100 = แรงกว่าตลาด · แกนตั้ง RS-Momentum > 100 = ความแรงเทียบตลาดกำลังเพิ่ม · "
               "ปกติจะหมุนตามเข็มนาฬิกา: กำลังฟื้น → นำตลาด → เริ่มชะลอ → ตามหลัง · หาง = ตำแหน่งย้อนหลังรายสัปดาห์ · "
               "เป็นสูตรประมาณเพื่อการศึกษา ไม่ใช่ JdK RRG ต้นฉบับ")
    c1, c2 = st.columns([3, 2])
    kind = c1.segmented_control("ชุด", ["US Sector (เทียบ S&P 500)", "กลุ่มอุตสาหกรรม SET100"],
                                default="US Sector (เทียบ S&P 500)", key="rrg_kind") or "US Sector (เทียบ S&P 500)"
    tail = c2.segmented_control("ความยาวหาง (สัปดาห์)", [4, 8, 13, 26], default=8, key="rrg_tail") or 8
    k = "US" if kind.startswith("US") else "TH"
    c, bench, names, bname = rrg_data(k, tuple(universes.get("TH", ())))
    ratio, mom = rrg_frame(c, bench)
    if ratio.empty:
        st.info("ข้อมูลย้อนหลังไม่พอคำนวณ RRG")
        return
    idx = ratio.index.intersection(mom.index)
    ratio, mom = ratio.loc[idx].dropna(how="all"), mom.loc[idx].dropna(how="all")
    picks = st.multiselect("แสดงเฉพาะ (เว้นว่าง = ทั้งหมด)", list(ratio.columns), key=f"rrg_pick_{k}",
                           format_func=lambda s: names.get(s, s))
    show = picks or list(ratio.columns)

    fig = go.Figure()
    xs, ys = [], []
    rows = []
    for s in show:
        r, m = ratio[s].dropna(), mom[s].dropna()
        j = r.index.intersection(m.index)[-(tail + 1):]
        if not len(j):
            continue
        rx, my = r.loc[j], m.loc[j]
        q = _quad(rx.iloc[-1], my.iloc[-1])
        clr = QUAD[q][0]
        xs += list(rx)
        ys += list(my)
        fig.add_scatter(x=rx, y=my, mode="lines+markers", line=dict(color=clr, width=1.5),
                        marker=dict(size=[4] * (len(j) - 1) + [11], color=clr),
                        text=[f"{d:%d/%m/%y}" for d in j], name=names.get(s, s), showlegend=False,
                        hovertemplate=f"<b>{names.get(s, s)}</b><br>%{{text}}<br>RS-Ratio %{{x:.2f}}<br>RS-Mom %{{y:.2f}}<extra></extra>")
        fig.add_annotation(x=rx.iloc[-1], y=my.iloc[-1], text=f"<b>{str(names.get(s, s)).split(' · ')[0]}</b>",
                           showarrow=False, yshift=12, font=dict(size=11, color=clr))
        rows.append({"กลุ่ม": names.get(s, s), "ตำแหน่ง": q, "RS-Ratio": rx.iloc[-1], "RS-Momentum": my.iloc[-1],
                     "Ratio เปลี่ยน (4 สัปดาห์)": rx.iloc[-1] - (rx.iloc[-5] if len(rx) > 4 else np.nan)})
    if not rows:
        st.info("ไม่มีข้อมูล")
        return
    dx = max(2.0, max(abs(np.array(xs) - 100)) * 1.15)
    dy = max(2.0, max(abs(np.array(ys) - 100)) * 1.15)
    for (x0, x1, y0, y1, q) in ((100, 100 + dx, 100, 100 + dy, "Leading"), (100, 100 + dx, 100 - dy, 100, "Weakening"),
                                (100 - dx, 100, 100 - dy, 100, "Lagging"), (100 - dx, 100, 100, 100 + dy, "Improving")):
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, fillcolor=QUAD[q][0], opacity=.07, line_width=0, layer="below")
        fig.add_annotation(x=x0 + (x1 - x0) * (.97 if x1 > 100 else .03), y=y0 + (y1 - y0) * (.95 if y1 > 100 else .05),
                           text=f"<b>{q}</b>", showarrow=False, font=dict(color=QUAD[q][0], size=13),
                           xanchor="right" if x1 > 100 else "left")
    fig.add_hline(y=100, line_color="gray", line_width=1)
    fig.add_vline(x=100, line_color="gray", line_width=1)
    fig.update_layout(height=560, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis=dict(title="RS-Ratio (ความแรงเทียบตลาด) →", range=[100 - dx, 100 + dx], zeroline=False),
                      yaxis=dict(title="RS-Momentum (ทิศทางความแรง) →", range=[100 - dy, 100 + dy], zeroline=False))
    st.caption(f"เทียบกับ {bname} · ราคาปิดรายสัปดาห์ · สัปดาห์ล่าสุดใช้ราคาถึง {c.index.max():%d/%m/%Y} · จุดใหญ่ = สัปดาห์ล่าสุด")
    st.plotly_chart(fig, width="stretch", key="rrg_fig")

    tb = pd.DataFrame(rows)
    order = {"Leading": 0, "Improving": 1, "Weakening": 2, "Lagging": 3}
    tb = tb.sort_values(["ตำแหน่ง", "RS-Ratio"], key=lambda s: s.map(order) if s.name == "ตำแหน่ง" else -s)
    tb["ตำแหน่ง"] = tb["ตำแหน่ง"].map(lambda q: f"{q} · {QUAD[q][1].split(' · ')[0]}")

    def _qc(v):
        q = v.split(" · ")[0]
        return f"color:{QUAD[q][0]};font-weight:600" if q in QUAD else ""
    st.dataframe(tb.style.map(_qc, subset=["ตำแหน่ง"]).format(
        {"RS-Ratio": "{:.2f}", "RS-Momentum": "{:.2f}", "Ratio เปลี่ยน (4 สัปดาห์)": "{:+.2f}"}),
        hide_index=True, width="stretch")
    st.caption(" · ".join(f":{'green' if q == 'Leading' else 'orange' if q == 'Weakening' else 'red' if q == 'Lagging' else 'blue'}[{q}] = {d}"
                          for q, (_, d) in QUAD.items()))


def render_breadth_tab(universes: dict):
    """universes = {"TH": tuple(yahoo SET100), "US": tuple(yahoo S&P 500)}"""
    _breadth_section(universes)
    st.divider()
    _rrg_section(universes)
    st.caption("ทุกตัวเลขในแท็บนี้คำนวณจากกฎคงที่ บอกสภาพปัจจุบัน ไม่ใช่การพยากรณ์ และไม่ใช่คำแนะนำการลงทุน")
