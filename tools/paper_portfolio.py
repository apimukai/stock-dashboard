"""แท็บ 💼 พอร์ตจำลองตามสัญญาณ
ใช้บันทึกสัญญาณซื้อใหม่ที่ GitHub Actions เก็บทุกวันทำการ (files/signal_log/newbuy_*.csv) และผลคำนวณ X7 จาก set_signals.newbuy_results
- ซื้อทุกไม้ไม้ละเท่ากันที่ราคาเปิดวันถัดจากสัญญาณ · ขายตามกฎ X7 (stop −8% + trailing 3×ATR)
- เตือนไม้ที่ใกล้เส้นขาย / เกิดสัญญาณขายแล้ว · กราฟกำไรสะสมเทียบกับเอาเงินก้อนเดียวกันไปซื้อดัชนี
alert_text() ใช้ร่วมกับ tools/daily_alert.py (สรุปสั้นสำหรับส่งอีเมล/แชท)
"""
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import set_signals as S

PF_MARKETS = {"TH": "🇹🇭 SET100", "US": "🇺🇸 S&P 500", "SEC": "🏭 US Sector", "MY": "⭐ รายชื่อของฉัน"}
CCY = {"TH": "บาท", "US": "$", "SEC": "$", "MY": "$"}
NEAR = 2.0  # % · ห่างเส้นขายไม่เกินเท่านี้ = ใกล้หลุด


def _index_series(market: str) -> pd.Series:
    try:
        ip = pd.read_csv(os.path.join(S.FILES, "assets_prices.csv"), encoding="utf-8-sig")
        ip = ip[ip["symbol"] == S.NB_INDEX[market]]
        return pd.Series(ip["close"].to_numpy(float), index=pd.to_datetime(ip["date"])).sort_index()
    except Exception:
        return pd.Series(dtype=float)


def trades(market: str, since=None) -> pd.DataFrame:
    """ไม้ที่ซื้อได้แล้ว + ไม้ที่รอซื้อ พร้อมคอลัมน์เสริม: เส้นขาย, ห่างเส้นขาย %, ผลอ่านวันนี้"""
    r = S.newbuy_results(S._nb_files(market), market)
    if r is None or r.empty:
        return pd.DataFrame()
    r = r.copy()
    if since is not None:
        r = r[pd.to_datetime(r["วันที่สัญญาณ"]) >= pd.Timestamp(since)]
    if "ผลตอบแทน %" not in r:
        r["ผลตอบแทน %"] = np.nan
    for c in ("เส้น stop", "เส้น trailing", "ขาย/ล่าสุด", "_closed"):
        if c not in r:
            r[c] = np.nan
    # หุ้นที่ขึ้นสัญญาณซ้ำระหว่างยังถือไม้เดิมอยู่ -> ไม่ซื้อเพิ่ม (1 หุ้นถือได้ทีละ 1 ไม้)
    r = r.sort_values(["วันที่สัญญาณ", "yahoo"])
    busy, keep = {}, []
    for i, x in r.iterrows():
        d = pd.Timestamp(x["วันที่สัญญาณ"])
        end = busy.get(x["yahoo"])
        if end is not None and d <= end:
            keep.append(False)
            continue
        keep.append(True)
        done = x["_closed"] == True  # noqa: E712
        busy[x["yahoo"]] = pd.Timestamp(x["ถึงวันที่"]) if done else pd.Timestamp.max
    r = r[keep].sort_values("วันที่สัญญาณ", ascending=False)
    line =r[["เส้น stop", "เส้น trailing"]].max(axis=1)
    r["เส้นขาย"] = line
    r["ห่างเส้นขาย %"] = (r["ขาย/ล่าสุด"] / line - 1) * 100
    try:
        t = S.load_cache(market)[0]
        now = dict(zip(t["yahoo"], t["verdict"])) if t is not None else {}
    except Exception:
        now = {}
    r["ผลอ่านวันนี้"] = r["yahoo"].map(now)
    r["_state"] = np.select(
        [r["สถานะ"].astype(str).str.startswith("🔴"), r["สถานะ"].astype(str).str.startswith("🟡"),
         r["สถานะ"].astype(str).str.startswith("🟢"), r["สถานะ"].astype(str).str.startswith("⏳")],
        ["closed", "sell", "open", "wait"], "other")
    return r


@st.cache_data(ttl=3600, show_spinner="กำลังคำนวณกราฟพอร์ต ...")
def equity_curve(rows: tuple, market: str, amount: float) -> pd.DataFrame:
    """rows = ((yahoo, วันซื้อ, ราคาซื้อ, วันขายหรือ None, ราคาขาย), ...) -> กำไรสะสมรายวัน (พอร์ต vs ดัชนี)"""
    if not rows:
        return pd.DataFrame()
    px = S.load_prices(tuple(sorted({r[0] for r in rows})), "1y")
    idx = _index_series(market)
    cost = S.NB_COST[market]
    start = min(pd.Timestamp(r[1]) for r in rows)
    closes = {}
    for y in {r[0] for r in rows}:
        df = px.get(y)
        if df is None or df.empty:
            continue
        c = df["Close"].copy()
        ix = pd.DatetimeIndex(c.index)
        c.index = ix.tz_convert("Asia/Bangkok").tz_localize(None).normalize() if ix.tz is not None else ix.normalize()
        closes[y] = c[~c.index.duplicated(keep="last")]
    if not closes:
        return pd.DataFrame()
    C = pd.DataFrame(closes).sort_index()
    C = C[C.index >= start]
    C = C[C.notna().mean(axis=1) >= 0.5].ffill()  # ใช้เฉพาะวันที่ตลาดเปิดจริง (หุ้นส่วนใหญ่มีราคา) -> แกนวันเดียวกันทุกตัว
    days = C.index
    ii = idx.reindex(idx.index.union(days)).ffill().reindex(days) if len(idx) else None
    pnl = pd.Series(0.0, index=days)
    inv = pd.Series(0.0, index=days)
    ipnl = pd.Series(0.0, index=days)
    for y, d_in, p_in, d_out, p_out in rows:
        if y not in C:
            continue
        c = C[y]
        d_in = pd.Timestamp(d_in)
        on = days >= d_in
        v = (amount * c / p_in - amount - amount * cost / 2).where(on, 0.0)
        held = pd.Series(np.where(on, amount, 0.0), index=days)
        if d_out is not None:
            d_out = pd.Timestamp(d_out)
            v[days >= d_out] = amount * p_out / p_in - amount - amount * cost
            held[days >= d_out] = 0.0
        if ii is not None:
            base = idx.asof(d_in - pd.Timedelta(days=1))
            if pd.notna(base):
                iv = (amount * ii / base - amount).where(on, 0.0)
                if d_out is not None:
                    iv[days >= d_out] = amount * idx.asof(d_out) / base - amount
                ipnl = ipnl.add(iv.fillna(0), fill_value=0)
        pnl = pnl.add(v.fillna(0), fill_value=0)
        inv = inv.add(held, fill_value=0)
    out = pd.DataFrame({"พอร์ต": pnl, "ดัชนี": ipnl, "เงินที่ลงอยู่": inv})
    return out


def _fmt_money(v, ccy):
    return f"{v:+,.0f}" if ccy == "บาท" else f"{'+' if v >= 0 else '−'}${abs(v):,.0f}"


def render_portfolio_tab():
    st.caption("ซื้อทุก \"สัญญาณซื้อใหม่\" ไม้ละเท่ากันที่ราคาเปิดวันทำการถัดไป · ขายตามกฎ X7 (stop −8% + trailing 3×ATR) · "
               "หักค่าซื้อขายโดยประมาณ · ไม้ที่ยังถือคิดจากราคาล่าสุด · เป็นการทดสอบกฎ ไม่ใช่คำแนะนำการลงทุน")
    c0, c1, c2 = st.columns([2, 1, 1])
    mk = c0.segmented_control("ตลาด", list(PF_MARKETS), format_func=PF_MARKETS.get, default="TH", key="pf_market",
                              label_visibility="collapsed") or "TH"
    ccy = CCY[mk]
    amount = c1.number_input(f"เงินต่อไม้ ({ccy})", min_value=1000, value=10000 if ccy == "บาท" else 1000, step=1000,
                             key=f"pf_amt_{mk}")
    since = c2.date_input("นับตั้งแต่วันที่สัญญาณ", value=pd.Timestamp("2026-11-18"), key=f"pf_since_{mk}",
                          format="DD/MM/YYYY")
    r = trades(mk, since)
    if r.empty:
        st.info("ยังไม่มีบันทึกสัญญาณซื้อใหม่ของตลาดนี้ในช่วงที่เลือก")
        return
    b = r[r["ผลตอบแทน %"].notna()]
    op, sl, cl, wt = (r[r["_state"] == k] for k in ("open", "sell", "closed", "wait"))
    pl = (b["ผลตอบแทน %"] / 100 * amount).sum()
    mk_pl = (b["ดัชนีช่วงเดียวกัน %"] / 100 * amount).sum(min_count=1) if "ดัชนีช่วงเดียวกัน %" in b else np.nan
    m = st.columns(3) + st.columns(2)
    m[0].metric("🟢 ถืออยู่", f"{len(op) + len(sl)} ไม้", f"เฉลี่ย {op['ผลตอบแทน %'].mean():+.2f}%" if len(op) else None)
    m[1].metric("🔴 ขายแล้ว", f"{len(cl)} ไม้",
                f"ชนะ {(cl['ผลตอบแทน %'] > 0).mean() * 100:.0f}%" if len(cl) else None, delta_color="off")
    m[2].metric("⏳ รอซื้อ", f"{len(wt)} ไม้")
    m[3].metric(f"กำไร/ขาดทุนรวม ({ccy})", _fmt_money(pl, ccy), f"{pl / (amount * max(len(b), 1)) * 100:+.2f}% ของเงินที่ใช้")
    if pd.notna(mk_pl):
        m[4].metric(f"ถ้าซื้อดัชนีแทน ({ccy})", _fmt_money(mk_pl, ccy), f"พอร์ตดีกว่า {_fmt_money(pl - mk_pl, ccy)}" if pl >= mk_pl else f"พอร์ตแย่กว่า {_fmt_money(pl - mk_pl, ccy)}",
                    delta_color="normal")

    # ---------------- เตือน ----------------
    warn = op[op["ห่างเส้นขาย %"] <= NEAR].sort_values("ห่างเส้นขาย %")
    if len(sl):
        st.error("🟡 **เกิดสัญญาณขายแล้ว (ขายที่ราคาเปิดวันทำการถัดไป):** " +
                 " · ".join(f"{x['หุ้น']} ({x['ผลตอบแทน %']:+.1f}%)" for _, x in sl.iterrows()))
    if len(warn):
        st.warning(f"⚠️ **ใกล้หลุดเส้นขาย (ห่างไม่ถึง {NEAR:.0f}%):** " +
                   " · ".join(f"{x['หุ้น']} ห่าง {x['ห่างเส้นขาย %']:.1f}% ({x['ผลตอบแทน %']:+.1f}%)" for _, x in warn.iterrows()))
    recent = cl[pd.to_datetime(cl["ถึงวันที่"]) >= pd.to_datetime(r["ถึงวันที่"]).max() - pd.Timedelta(days=4)]
    if len(recent):
        st.info("🔴 **เพิ่งขายไป:** " + " · ".join(f"{x['หุ้น']} {x['ผลตอบแทน %']:+.1f}% ({pd.Timestamp(x['ถึงวันที่']):%d/%m})"
                                                   for _, x in recent.iterrows()))
    if len(wt):
        st.info("⏳ **สัญญาณใหม่ รอซื้อราคาเปิดวันทำการถัดไป:** " + " · ".join(wt["หุ้น"]))

    # ---------------- กราฟกำไรสะสม ----------------
    rows = tuple((x["yahoo"], x["ซื้อวันที่"], float(x["ราคาซื้อ"]),
                  x["ถึงวันที่"] if x["_closed"] == True else None,
                  float(x["ขาย/ล่าสุด"]) if x["_closed"] == True else None) for _, x in b.iterrows())
    eq = equity_curve(rows, mk, float(amount))
    if not eq.empty:
        fig = go.Figure()
        fig.add_scatter(x=eq.index, y=eq["พอร์ต"], name="พอร์ตจำลอง", line=dict(color="#2ca02c", width=2.5),
                        hovertemplate="%{x|%d/%m/%Y}<br>พอร์ต %{y:+,.0f}<extra></extra>")
        fig.add_scatter(x=eq.index, y=eq["ดัชนี"], name=f"ซื้อ {S.NB_INDEX[mk]} แทน", line=dict(color="#888", dash="dot"),
                        hovertemplate="%{x|%d/%m/%Y}<br>ดัชนี %{y:+,.0f}<extra></extra>")
        fig.add_bar(x=eq.index, y=eq["เงินที่ลงอยู่"], name="เงินที่ลงอยู่", yaxis="y2", marker_color="rgba(31,119,180,0.15)",
                    hovertemplate="%{x|%d/%m/%Y}<br>ลงอยู่ %{y:,.0f}<extra></extra>")
        fig.add_hline(y=0, line_color="#bbb", line_width=1)
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
                          title=dict(text=f"กำไร/ขาดทุนสะสม ({ccy})", font=dict(size=14)),
                          legend=dict(orientation="h", y=-0.15),
                          xaxis=dict(rangebreaks=[dict(bounds=["sat", "mon"])]),
                          yaxis2=dict(overlaying="y", side="right", showgrid=False, showticklabels=False))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    # ---------------- ตาราง ----------------
    num = {k: st.column_config.NumberColumn(format="%,.2f") for k in ["ราคาซื้อ", "ขาย/ล่าสุด", "เส้นขาย"]}
    pct = {k: st.column_config.NumberColumn(format="%+.2f%%") for k in ["ผลตอบแทน %", "ชนะดัชนี %"]}
    hold = pd.concat([sl, op]).copy()
    if len(hold):
        hold["กำไร (" + ccy + ")"] = hold["ผลตอบแทน %"] / 100 * amount
        hold["ยังเป็นซื้อ"] = hold["ผลอ่านวันนี้"].eq("ซื้อ")
        st.markdown(f"**🟢 ไม้ที่ถืออยู่ ({len(hold)})** · เรียงจากใกล้เส้นขายที่สุด")
        cols = ["หุ้น", "✅", "สถานะ", "ซื้อวันที่", "ราคาซื้อ", "ขาย/ล่าสุด", "ผลตอบแทน %", "กำไร (" + ccy + ")",
                "เส้นขาย", "ห่างเส้นขาย %", "ยังเป็นซื้อ", "ถือ (วันทำการ)"]
        st.dataframe(
            hold.sort_values("ห่างเส้นขาย %")[cols], hide_index=True, width="stretch",
            column_config={**num, **pct, "กำไร (" + ccy + ")": st.column_config.NumberColumn(format="%+,.0f"),
                           "ห่างเส้นขาย %": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=15),
                           "ยังเป็นซื้อ": st.column_config.CheckboxColumn(help="วันนี้ผลอ่านยังเป็น \"ซื้อ\" อยู่หรือไม่")})
    if len(cl):
        with st.expander(f"🔴 ไม้ที่ขายแล้ว ({len(cl)})"):
            cl = cl.assign(**{"กำไร (" + ccy + ")": cl["ผลตอบแทน %"] / 100 * amount})
            st.dataframe(cl[["หุ้น", "✅", "สถานะ", "ซื้อวันที่", "ราคาซื้อ", "ถึงวันที่", "ขาย/ล่าสุด", "ผลตอบแทน %",
                             "กำไร (" + ccy + ")", "ชนะดัชนี %", "ถือ (วันทำการ)"]],
                         hide_index=True, width="stretch",
                         column_config={**num, **pct, "กำไร (" + ccy + ")": st.column_config.NumberColumn(format="%+,.0f")})
    st.caption("บันทึกสัญญาณบางวันอาจขาด (GitHub Actions ไม่ได้รัน) ไม้ของวันนั้นจึงไม่อยู่ในพอร์ต · "
               "หุ้นที่ขึ้นสัญญาณซ้ำขณะยังถือไม้เดิมอยู่จะไม่ซื้อเพิ่ม · ผลในอดีตไม่รับประกันอนาคต")


def _join(items, n: int = 12) -> str:
    items = list(items)
    return ", ".join(items[:n]) + (f" และอีก {len(items) - n} ตัว" if len(items) > n else "")


def alert_text(markets=("TH",), since="2026-11-18") -> str:
    """สรุปสั้นสำหรับแจ้งเตือนรายวัน: สัญญาณขาย / ใกล้หลุด / เพิ่งขาย / สัญญาณใหม่ / ภาพรวมพอร์ต"""
    lines = []
    for mk in markets:
        r = trades(mk, since)
        if r.empty:
            continue
        b = r[r["ผลตอบแทน %"].notna()]
        op, sl, cl, wt = (r[r["_state"] == k] for k in ("open", "sell", "closed", "wait"))
        last = pd.to_datetime(r["ถึงวันที่"]).max()
        lines.append(f"{PF_MARKETS[mk]} · ราคาถึง {last:%d/%m/%Y}")
        lines.append(f"ถืออยู่ {len(op) + len(sl)} ไม้ (เฉลี่ย {op['ผลตอบแทน %'].mean():+.2f}%) · ขายแล้ว {len(cl)} · "
                     f"รอซื้อ {len(wt)} · เฉลี่ยทุกไม้ {b['ผลตอบแทน %'].mean():+.2f}%")
        if len(sl):
            lines.append("🟡 สัญญาณขาย (ขายราคาเปิดพรุ่งนี้): " + _join(f"{x['หุ้น']} {x['ผลตอบแทน %']:+.1f}%" for _, x in sl.iterrows()))
        rc = cl[pd.to_datetime(cl["ถึงวันที่"]) >= last - pd.Timedelta(days=1)]
        if len(rc):
            lines.append("🔴 เพิ่งขาย: " + _join(f"{x['หุ้น']} {x['ผลตอบแทน %']:+.1f}%" for _, x in rc.iterrows()))
        w = op[op["ห่างเส้นขาย %"] <= NEAR].sort_values("ห่างเส้นขาย %")
        if len(w):
            lines.append(f"⚠️ ใกล้เส้นขาย (<{NEAR:.0f}%): " + _join(f"{x['หุ้น']} ห่าง {x['ห่างเส้นขาย %']:.1f}%" for _, x in w.iterrows()))
        if len(wt):
            lines.append("⏳ สัญญาณซื้อใหม่: " + _join(wt["หุ้น"]))
        lines.append("")
    lines.append("ทดสอบกฎ X7 ตามสัญญาณในแดชบอร์ด ไม่ใช่คำแนะนำการลงทุน · https://apimukai-stock-dashboard.streamlit.app")
    return "\n".join(lines)
