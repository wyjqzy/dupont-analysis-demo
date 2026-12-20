# -*- coding: utf-8 -*-
"""
上市公司杜邦分析可视化 · 网页版（Streamlit）
由原 Jupyter Notebook 改造：输入股票代码 -> AKShare 取年报 -> 三因子杜邦拆解
-> 连环替代法归因 -> 分解树 / 趋势 / 瀑布 / 贡献堆积 可视化。

运行：
    pip install -r requirements.txt
    streamlit run app.py
浏览器自动打开 http://localhost:8501
"""

import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ----------------------------------------------------------------------------
# 字体自动探测（解决中文字体变成方框的问题）
# ----------------------------------------------------------------------------
from matplotlib import font_manager

def setup_chinese_font():
    candidates = [
        "Microsoft YaHei", "SimHei", "SimSun",               # Windows
        "PingFang SC", "Hiragino Sans GB", "STHeiti",        # macOS
        "WenQuanYi Micro Hei", "WenQuanYi Zen Hei",          # Linux 文泉驿
        "Noto Sans CJK SC", "Noto Sans SC", "Noto Sans CJK JP", # Noto
        "Source Han Sans SC", "Source Han Sans CN",          # 思源黑体
        "Droid Sans Fallback",
    ]
    # 当前环境已注册的所有字体名
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((c for c in candidates if c in available), None)

    # 如果列表没匹配上，再模糊查找含中文/黑体/Noto的字体
    if chosen is None:
        for f in font_manager.fontManager.ttflist:
            low = f.name.lower()
            if any(k in low for k in ["yahei", "hei", "song", "cjk", "noto", "wqy", "pingfang"]):
                chosen = f.name
                break

    if chosen is None:
        chosen = "DejaVu Sans"
        print("[警告] 未找到系统中文字体，图表中文可能显示为方框。Linux请安装：sudo apt-get install -y fonts-wqy-microhei fonts-noto-cjk")

    matplotlib.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams["figure.facecolor"] = "white"
    print(f"[字体] 当前使用中文字体: {chosen}")
    return chosen

CHINESE_FONT = setup_chinese_font()


C_NAVY, C_BLUE, C_LBLUE = "#1F3864", "#2E75B6", "#9DC3E6"
C_ORANGE, C_GREEN, C_GREY = "#C55A11", "#548235", "#595959"
C_RED = "#C00000"

st.set_page_config(page_title="上市公司杜邦分析可视化", page_icon="📊", layout="wide")



# ----------------------------------------------------------------------------
# 1. 数据获取（AKShare · 新浪财经年报指标）
#    若你原 Notebook 里的 load_data 已跑通，可直接把那个函数整体替换到这里。
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False, ttl=3600)
def load_data(code: str, start_year: int) -> pd.DataFrame:
    import akshare as ak

    try:
        raw = ak.stock_financial_analysis_indicator(symbol=code, start_year=str(start_year))
    except TypeError:
        raw = ak.stock_financial_analysis_indicator(symbol=code)

    df = raw.copy()
    df["日期"] = pd.to_datetime(df["日期"], errors="coerce")
    df = df[df["日期"].dt.month == 12]

    def pick(keys, exclude=()):
        cols = [str(c) for c in df.columns]
        # 1. 精确匹配优先
        for k in keys:
            if k in cols:
                return k
        # 2. 包含匹配，排除干扰列
        for c in cols:
            if all(k in c for k in keys) and not any(bad in c for bad in exclude):
                return c
        return None

    colmap = {
        "日期": "日期",
        "npm": pick(["销售净利率"], exclude=["增长", "同比"]),
        "tat": pick(["总资产周转率"], exclude=["增长", "同比"]),
        "roe_report": pick(["净资产收益率"], exclude=["增长", "同比"]),
        "debt_ratio": pick(["资产负债率"], exclude=["增长", "同比"]),
        "assets": pick(["总资产(元)", "总资产"], exclude=["增长", "同比", "周转", "报酬", "利润"]),
    }
    colmap = {k: v for k, v in colmap.items() if v is not None}
    df = df[list(colmap.values())].rename(columns={v: k for k, v in colmap.items()})

    for c in df.columns:
        if c != "日期":
            df[c] = (
                df[c]
                .astype(str)
                .str.replace(",", "", regex=False)
                .str.replace("元", "", regex=False)
            )
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["npm", "tat", "roe_report", "debt_ratio", "assets"])
    df["year"] = df["日期"].dt.year
    return df.sort_values("year").reset_index(drop=True)


@st.cache_data(show_spinner=False, ttl=3600)
def get_company_name(code: str) -> str:
    try:
        import akshare as ak
        if code.startswith(("6", "9")):
            symbol = f"{code}.SH"
        else:
            symbol = f"{code}.SZ"
        raw = ak.stock_financial_analysis_indicator_em(symbol=symbol, indicator="按报告期")
        if len(raw):
            return str(raw["SECURITY_NAME_ABBR"].iloc[0]).strip()
    except Exception:
        pass
    return code


# ----------------------------------------------------------------------------
# 2. 杜邦指标计算 + 连环替代法归因（与原 Notebook 完全一致）
# ----------------------------------------------------------------------------
def calc_dupont(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["equity_ratio"] = 100 - d["debt_ratio"]
    d["em"] = 100 / d["equity_ratio"]
    d["roe"] = d["npm"] * d["tat"] * d["em"]
    d["gap"] = d["roe"] - d["roe_report"]

    # 连环替代
    d["d_roe"] = d["roe"].diff()
    d["c_npm"] = (d["npm"] - d["npm"].shift()) * d["tat"].shift() * d["em"].shift()
    d["c_tat"] = d["npm"] * (d["tat"] - d["tat"].shift()) * d["em"].shift()
    d["c_em"] = d["npm"] * d["tat"] * (d["em"] - d["em"].shift())

    # 同比变动（用 d，并且放在 return 前面）
    d["d_npm"] = d["npm"].diff()
    d["d_tat"] = d["tat"].diff()
    d["d_em"] = d["em"].diff()

    return d


# ----------------------------------------------------------------------------
# 3. 可视化
# ----------------------------------------------------------------------------
def fig_tree(d: pd.DataFrame, name: str, idx: int = -1) -> plt.Figure:
    """图1 杜邦分解树（Matplotlib 静态图，复刻原 Notebook）"""
    r = d.iloc[idx]
    year_label = f"{int(r['year'])}A"
    fig, ax = plt.subplots(figsize=(11.6, 5.3), dpi=140)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")

    def box(x, y, w, h, title, value="", sub="", fc="#EAF1F8", ec=C_BLUE, fs=11):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.02,rounding_size=0.12",
                                    linewidth=1.4, edgecolor=ec, facecolor=fc, zorder=3))
        cx = x + w / 2
        # 注意：不传 fontfamily，统一使用 rcParams 里的中文字体
        ax.text(cx, y - 0.26, title, ha="center", va="top", fontsize=fs - 1,
                color=C_NAVY, fontweight="bold", zorder=4)
        if value:
            ax.text(cx, y + h * 0.40, value, ha="center", va="center", fontsize=fs + 4,
                    color=C_NAVY, fontweight="bold", zorder=4)
        if sub:
            ax.text(cx, y + 0.12, sub, ha="center", va="bottom", fontsize=fs - 2.5,
                    color=C_GREY, zorder=4)

    def arrow(p1, p2):
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=13,
                                     linewidth=1.2, color="#8EA9C1", shrinkA=1, shrinkB=3))

    # 右侧 ROE 结果框
    box(9.35, 2.15, 2.55, 1.95, "净资产收益率（ROE）", f"{r['roe']:.2f}%",
        year_label, fc="#FFF3E6", ec=C_ORANGE, fs=12)

    # 中间三因子框
    fx, fw, fh = 5.35, 2.70, 1.25
    ys = [4.45, 2.42, 0.40]
    box(fx, ys[0], fw, fh, "销售净利率", f"{r['npm']:.2f}%", "盈利能力")
    box(fx, ys[1], fw, fh, "总资产周转率", f"{r['tat']:.3f} 次", "营运能力")
    box(fx, ys[2], fw, fh, "权益乘数", f"{r['em']:.3f} 倍", "偿债能力")

    # 左侧公式框
    dx, dw, dh = 0.45, 3.90, 1.15
    details = [
        ("净利润 ÷ 营业收入", "每 100 元收入留下多少利润"),
        ("营业收入 ÷ 平均总资产", "1 元资产一年做多少收入"),
        ("平均总资产 ÷ 平均净资产", "1 元自有资金撬动多少资产"),
    ]
    for i, (f, note) in enumerate(details):
        y = ys[i] + (fh - dh) / 2
        box(dx, y, dw, dh, f, note, fc="white", ec="#B4C6E7", fs=10)
        arrow((dx + dw, y + dh / 2), (fx, ys[i] + fh / 2))

    for i in range(3):
        arrow((fx + fw, ys[i] + fh / 2), (9.35, 3.25))

    for i in range(2):
        y = ys[i] + (ys[i + 1] - ys[i] - fh) / 2
        ax.text(fx + fw / 2, y, "×", ha="center", va="center", fontsize=15,
                color="#8EA9C1", zorder=5)

    ax.set_title(f"{name} 杜邦分析分解图 · {year_label}", fontsize=15,
                 fontweight="bold", color=C_NAVY, loc="left", pad=10)
    fig.subplots_adjust(left=0.05, right=0.98, top=0.92, bottom=0.05)
    return fig




def fig_trend(d: pd.DataFrame, name: str, show_years: int) -> go.Figure:
    """图2 ROE 与三大驱动因子趋势（Plotly 双轴）"""
    t = d.tail(show_years)
    x = t["year"].astype(str) + "A"
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.14,
                        row_heights=[0.58, 0.42],
                        subplot_titles=("ROE 与销售净利率（%）", "总资产周转率（次）与权益乘数（倍）"),
                        specs=[[{"secondary_y": False}], [{"secondary_y": True}]])

    fig.add_trace(go.Scatter(x=x, y=t["roe"], name="ROE", mode="lines+markers",
                             line=dict(color=C_ORANGE, width=3.5),
                             marker=dict(size=9)),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=t["npm"], name="销售净利率", mode="lines+markers",
                             line=dict(color=C_BLUE, width=2, dash="dot"),
                             marker=dict(size=6)),
                  row=1, col=1)
    fig.add_trace(go.Bar(x=x, y=t["tat"], name="总资产周转率(次)", marker_color=C_LBLUE,
                         hovertemplate="%{x}  %{y:.3f} 次<extra>总资产周转率</extra>"),
                  row=2, col=1, secondary_y=False)
    fig.add_trace(go.Scatter(x=x, y=t["em"], name="权益乘数(倍)", mode="lines+markers",
                             line=dict(color=C_NAVY, width=2.5),
                             marker=dict(size=8),
                             hovertemplate="%{x}  %{y:.3f} 倍<extra>权益乘数</extra>"),
                  row=2, col=1, secondary_y=True)

    fig.update_yaxes(title_text="%", row=1, col=1)
    fig.update_yaxes(title_text="次", row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="倍", row=2, col=1, secondary_y=True, showgrid=False, tickformat="")
    fig.update_layout(template="plotly_white", height=620, hovermode="x unified", bargap=0.45,
                      title=dict(text=f"{name} ROE 与驱动因子趋势", x=0.01,
                                 font=dict(size=17, color=C_NAVY)),
                      legend=dict(orientation="h", yanchor="bottom", y=-0.18, x=0),
                      margin=dict(l=60, r=60, t=70, b=70))
    return fig



def fig_waterfall(d: pd.DataFrame, name: str) -> go.Figure:
    """图3 ROE 变动归因瀑布（最近两年）"""
    t = d.tail(2)
    if len(t) < 2:
        return go.Figure()
    prev, cur = t.iloc[0], t.iloc[1]
    labels = [f"{int(prev['year'])}A ROE", "销售净利率", "总资产周转率", "权益乘数",
              f"{int(cur['year'])}A ROE"]
    vals = [prev["roe"], cur["c_npm"], cur["c_tat"], cur["c_em"], cur["roe"]]
    measures = ["absolute", "relative", "relative", "relative", "total"]
    colors = [C_ORANGE,
              C_GREEN if cur["c_npm"] >= 0 else C_RED,
              C_GREEN if cur["c_tat"] >= 0 else C_RED,
              C_GREEN if cur["c_em"] >= 0 else C_RED,
              C_ORANGE]
    fig = go.Figure(go.Waterfall(
        x=labels, y=vals, measure=measures,
        text=[f"{v:.2f}%" if i in (0, 4) else f"{v:+.2f}pct" for i, v in enumerate(vals)],
        textposition="outside",
        connector=dict(line=dict(color="#999999")),
        increasing=dict(marker=dict(color=C_GREEN)),
        decreasing=dict(marker=dict(color=C_RED)),
        totals=dict(marker=dict(color=C_ORANGE)),
    ))
    fig.update_layout(template="plotly_white", height=480, bargap=0.35,
                      title=dict(text=f"{name} ROE 变动归因（{int(prev['year'])} → {int(cur['year'])}）",
                                 x=0.01, font=dict(size=17, color=C_NAVY)),
                      yaxis_title="%", margin=dict(l=60, r=30, t=70, b=50))
    return fig


def fig_contrib(d: pd.DataFrame, name: str, show_years: int) -> go.Figure:
    """图4 因子贡献堆积柱 + ROE 变动合计折线"""
    t = d.tail(show_years)
    x = t["year"].astype(str) + "A"
    fig = go.Figure()
    fig.add_trace(go.Bar(x=x, y=t["c_npm"], name="销售净利率", marker_color=C_BLUE))
    fig.add_trace(go.Bar(x=x, y=t["c_tat"], name="总资产周转率", marker_color=C_GREEN))
    fig.add_trace(go.Bar(x=x, y=t["c_em"], name="权益乘数", marker_color="#BF9000"))
    fig.add_trace(go.Scatter(x=x, y=t["d_roe"], name="ROE 变动合计", mode="lines+markers",
                             line=dict(color=C_ORANGE, width=3), marker=dict(size=9, symbol="diamond")))
    fig.update_layout(template="plotly_white", height=520, barmode="relative", bargap=0.4,
                      title=dict(text=f"{name} ROE 变动的因子贡献（百分点）", x=0.01,
                                 font=dict(size=17, color=C_NAVY)),
                      yaxis_title="对 ROE 的影响（百分点）",
                      legend=dict(orientation="h", yanchor="bottom", y=-0.15, x=0),
                      margin=dict(l=60, r=30, t=70, b=60))
    fig.add_hline(y=0, line_color="#888888", line_width=1)
    return fig

def report_text(d: pd.DataFrame, idx: int = -1, name: str = "") -> str:
    r = d.iloc[idx]
    lines = [f"**{name} {int(r['year'])}年报 杜邦诊断**", ""]

    # 因子等级
    mv = "强" if r["npm"] >= 25 else ("中等" if r["npm"] >= 10 else "偏弱")
    tv = "快" if r["tat"] >= 0.8 else ("中等" if r["tat"] >= 0.4 else "慢")
    lv = "偏高" if r["em"] >= 2 else ("适中" if r["em"] >= 1.5 else "偏低")

    if r["npm"] >= 25 and r["tat"] < 0.8:
        mode = "高毛利、低周转的品牌型盈利模式"
    elif r["npm"] < 25 and r["tat"] >= 0.8:
        mode = "低毛利、高周转的效率型盈利模式"
    elif r["em"] >= 2:
        mode = "依靠杠杆拉动的负债驱动模式"
    else:
        mode = "盈利、周转、杠杆相对均衡的模式"

    lines.append(
        f"1. ROE 为 {r['roe']:.2f}%，由【销售净利率 {r['npm']:.2f}%（{mv}）、总资产周转率 {r['tat']:.3f} 次（{tv}）、权益乘数 {r['em']:.2f} 倍（杠杆{lv}）】三因子构成，属于{mode}。"
    )

    # 判断连环替代贡献列是否存在
    need_cols = {"d_roe", "c_npm", "c_tat", "c_em", "roe_report", "gap"}
    if idx != 0 and need_cols.issubset(d.columns):
        c_dict = {
            "销售净利率贡献": r["c_npm"],
            "总资产周转率贡献": r["c_tat"],
            "权益乘数贡献": r["c_em"]
        }
        main_factor = max(c_dict, key=lambda k: abs(c_dict[k]))
        direction = "上升" if r["d_roe"] >= 0 else "下降"
        detail = (f"销售净利率贡献:{r['c_npm']:.2f}pct，"
                  f"总资产周转率贡献:{r['c_tat']:.2f}pct，"
                  f"权益乘数贡献:{r['c_em']:.2f}pct")

        lines.append(
            f"2. ROE 较上年{direction} {abs(r['d_roe']):.2f} 个百分点（{detail}），变动的主导因素是 {main_factor}。"
            f"披露 ROE {r['roe_report']:.2f}%，与杜邦口径相差 {r['gap']:+.2f}pct。差异主要来自平均余额口径与少数股东权益处理。"
        )
    return "\n".join(lines)



# ----------------------------------------------------------------------------
# 4. 页面
# ----------------------------------------------------------------------------
def main():
    st.title("📊 上市公司杜邦分析可视化")
    st.caption("三因子杜邦拆解 · 连环替代法归因 · 分解树 / 趋势 / 瀑布 / 贡献堆积")

    with st.sidebar:
        st.header("参数设置")
        code = st.text_input("股票代码", value="600519", help="如 600519 贵州茅台 / 000858 五粮液 / 300750 宁德时代")
        start_year = st.number_input("起始年份（含）", min_value=2000, max_value=2025, value=2019, step=1)
        show_years = st.slider("图表最多展示最近几年", min_value=3, max_value=8, value=6)
        st.divider()
        st.caption("数据源：AKShare（新浪财经年报）\n\n口径：销售净利率 × 总资产周转率 × 权益乘数")
        run = st.button("🚀 开始分析", type="primary", use_container_width=True)

    if not run:
        st.info("👈 在左侧输入股票代码，点击「开始分析」。默认示例：贵州茅台 600519。")
        st.markdown(
            "**网页版相对 Notebook 的变化**\n"
            "- 参数改为左侧表单，无需改代码；\n"
            "- 图表改为网页交互图（可缩放、悬停、下载 PNG）；\n"
            "- 数据带缓存，重复查询不重复请求；\n"
            "- `streamlit run app.py` 即可在浏览器打开，也可部署到 Streamlit Community Cloud。"
        )
        return

    code = code.strip()
    if not (code.isdigit() and len(code) == 6):
        st.error("请输入 6 位数字股票代码，例如 600519。")
        return

    try:
        raw = load_data(code, int(start_year))
    except Exception as e:
        st.error(f"数据拉取失败：{e}\n\n可检查网络，或把原 Notebook 中已跑通的 `load_data` 函数替换到 app.py。")
        return

    if raw.empty:
        st.warning("未取到年报数据，请更换代码或调小起始年份。")
        return

    df = calc_dupont(raw)
    name = get_company_name(code)
    show = df.tail(show_years).copy()

    # 顶部指标卡
    last = df.iloc[-1]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("最新 ROE（杜邦）", f"{last['roe']:.2f}%")
    c2.metric("销售净利率", f"{last['npm']:.2f}%")
    c3.metric("总资产周转率", f"{last['tat']:.3f} 次")
    c4.metric("权益乘数", f"{last['em']:.3f} 倍")
    st.caption(f"标的：{name}（{code}） · 数据区间 {int(df['year'].min())}–{int(df['year'].max())} · 最新年报 {int(last['year'])}A")

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["🌳 杜邦分解树", "📈 因子趋势", "💧 ROE 变动瀑布", "🧱 因子贡献堆积", "📄 指标明细", "📋 自动诊断结论"])

    with tab1:
        st.pyplot(fig_tree(df, name))

    with tab2:
        st.plotly_chart(fig_trend(df, name, show_years), use_container_width=True)

    with tab3:
        st.plotly_chart(fig_waterfall(df, name), use_container_width=True)

    with tab4:
        st.plotly_chart(fig_contrib(df, name, show_years), use_container_width=True)

    with tab5:
        table = show[["year", "npm", "tat", "em", "roe", "roe_report", "debt_ratio", "assets"]].copy()
        table["year"] = table["year"].astype(str) + "A"
        table["assets"] = table["assets"] / 1e8
        table = table.rename(columns={
            "year": "年份", "npm": "销售净利率(%)", "tat": "总资产周转率(次)",
            "em": "权益乘数(倍)", "roe": "ROE-杜邦(%)", "roe_report": "ROE-披露(%)",
            "debt_ratio": "资产负债率(%)", "assets": "总资产(亿元)"})
        st.dataframe(table.round(2).set_index("年份"), use_container_width=True)
        st.caption("说明：杜邦口径 ROE = 销售净利率 × 总资产周转率 × 权益乘数；与披露 ROE 的差异来自四舍五入与口径。")
        
    with tab6:
        st.markdown(report_text(df, idx=-1, name=name))


if __name__ == "__main__":
    main()
#（注：内容由AI生成）
