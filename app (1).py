"""
B2B Sales Lead Allocation DSS  -  Dashboard (Streamlit)
Tầng 1 (dự báo xác suất) đã chạy xong trên Colab -> đọc kết quả từ thư mục dss_data/
Tầng 2 (tối ưu hóa MILP) chạy trực tiếp tại đây để phản hồi các kịch bản what-if.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import kron, identity, csr_matrix
from scipy.stats import chi2_contingency

st.set_page_config(page_title="B2B Sales Lead Allocation DSS", page_icon="📊", layout="wide")
DATA = Path(__file__).parent / "dss_data"


# ----------------------------------------------------------------------------
# 1. NẠP DỮ LIỆU (đọc 1 lần, lưu bộ nhớ đệm)
# ----------------------------------------------------------------------------
@st.cache_data
def load():
    od = pd.read_csv(DATA / "open_deals.csv")          # 2.089 deal đang mở
    P = np.load(DATA / "P.npy")                        # ma trận P_ij (2089 x 30)
    cs = pd.read_csv(DATA / "closed_summary.csv")      # lịch sử theo (nhân viên, sản phẩm)
    with open(DATA / "meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    return od, P, cs, meta


od, P, cs, meta = load()
agents = meta["agents"]
n, k = P.shape
price = od["sales_price"].values.astype(float)
EV = P * price[:, None]                                # EV_ij = P_ij x giá deal i
agent_idx = {a: j for j, a in enumerate(agents)}
cur = od["sales_agent"].map(agent_idx).values          # người đang phụ trách hiện tại


# ----------------------------------------------------------------------------
# 2. TẦNG 2: BỘ GIẢI MILP
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def run_milp(cap, absent, forced):
    """absent: tuple chỉ số nhân viên nghỉ | forced: tuple các cặp (deal i, nhân viên j) bị khóa cứng."""
    c = -EV.ravel()                                                       # milp tìm MIN nên đổi dấu
    A_deal = kron(identity(n), csr_matrix(np.ones((1, k))), format="csr")   # mỗi deal <= 1 người
    A_agent = kron(csr_matrix(np.ones((1, n))), identity(k), format="csr")  # mỗi người <= cap deal
    cap_vec = np.array([0.0 if j in absent else float(cap) for j in range(k)])
    lb, ub = np.zeros(n * k), np.ones(n * k)
    for i, j in forced:
        lb[i * k + j] = 1                                                 # khóa cứng: x[i,j] = 1
    res = milp(c, integrality=np.ones(n * k), bounds=Bounds(lb, ub),
               constraints=[LinearConstraint(A_deal, -np.inf, 1.0),
                            LinearConstraint(A_agent, -np.inf, cap_vec)])
    if not res.success:
        return None
    return np.round(res.x).reshape(n, k).astype(int)


# ----------------------------------------------------------------------------
# 3. THANH BÊN: NGÔN NGỮ + ĐIỀU KHIỂN WHAT-IF
# ----------------------------------------------------------------------------
lang = st.sidebar.radio("🌐 Ngôn ngữ / Language", ["Tiếng Việt", "English"], horizontal=True)
EN = lang == "English"


def t(vi, en):
    return en if EN else vi


st.sidebar.header(t("🎛️ Kịch bản What-If", "🎛️ What-If Scenario"))
cap = st.sidebar.slider(t("Công suất tối đa mỗi nhân viên (deal)", "Max deals per sales rep"), 5, 100, 40, 5,
                        help=t("Số deal tối đa một người xử lý trong kỳ.", "Max number of deals one rep can work in the period."))
absent_names = st.sidebar.multiselect(t("Nhân viên nghỉ phép / vắng mặt", "Unavailable reps"), agents)
absent = tuple(sorted(agent_idx[a] for a in absent_names))

st.sidebar.subheader(t("Khóa cứng thủ công (VIP)", "Manual override (VIP)"))
top_deals = od.nlargest(30, "sales_price")
none_lbl = t("— Không khóa —", "— None —")
deal_labels = {r.opportunity_id: f"{r.opportunity_id} · {r['product']} · ${r.sales_price:,.0f}"
               for _, r in top_deals.iterrows()}
ov_deal = st.sidebar.selectbox(t("Deal cần khóa", "Deal to lock"), [none_lbl] + list(deal_labels),
                               format_func=lambda v: v if v == none_lbl else deal_labels[v])
active_names = [a for a in agents if a not in absent_names]
ov_agent = st.sidebar.selectbox(t("Giao cho nhân viên", "Assign to rep"), [none_lbl] + active_names)
forced = ()
if ov_deal != none_lbl and ov_agent != none_lbl:
    forced = ((int(od.index[od["opportunity_id"] == ov_deal][0]), agent_idx[ov_agent]),)
st.sidebar.caption(t("Công suất chỉ là giả định để minh họa; hãy thử các mức khác nhau.",
                     "Capacity is an illustrative assumption; try different levels."))

# ----------------------------------------------------------------------------
# 4. TIÊU ĐỀ
# ----------------------------------------------------------------------------
st.title(t("📊 DSS Phân bổ cơ hội bán hàng B2B", "📊 B2B Sales Lead Allocation DSS"))
st.markdown(t(
    "**Tầng 1:** dự báo xác suất chốt đơn (LightGBM + hiệu chuẩn)  →  **Tầng 2:** tối ưu hóa phân bổ dưới giới hạn công suất (MILP)",
    "**Layer 1:** win-probability forecast (LightGBM + calibration)  →  **Layer 2:** capacity-constrained allocation (MILP)"))

tab1, tab2, tab3 = st.tabs([
    t("1️⃣ Dữ liệu lịch sử", "1️⃣ Historical data"),
    t("2️⃣ Tầng 1: Dự báo", "2️⃣ Layer 1: Forecast"),
    t("3️⃣ Tầng 2: Tối ưu hóa", "3️⃣ Layer 2: Optimization"),
])

# ----------------------------------------------------------------------------
# TAB 1: DỮ LIỆU LỊCH SỬ
# ----------------------------------------------------------------------------
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(t("Deal đã đóng", "Closed deals"), f"{meta['n_closed']:,}")
    c2.metric(t("Tỷ lệ thắng lịch sử", "Historical win rate"), f"{meta['win_rate']*100:.1f}%")
    c3.metric(t("Deal đang mở", "Open deals"), f"{n:,}")
    c4.metric(t("Giá trị phễu mở", "Open pipeline value"), f"${price.sum():,.0f}")

    left, right = st.columns([3, 2])
    with left:
        st.subheader(t("Tỷ lệ thắng theo nhân viên × sản phẩm", "Win rate by rep × product"))
        min_deals = st.slider(t("Chỉ hiện ô có ít nhất N deal", "Show cells with at least N deals"), 1, 50, 10)
        piv_w = cs.pivot(index="sales_agent", columns="product", values="wins")
        piv_d = cs.pivot(index="sales_agent", columns="product", values="deals")
        rate = (piv_w / piv_d * 100).where(piv_d >= min_deals)
        fig = go.Figure(go.Heatmap(
            z=rate.values, x=rate.columns, y=rate.index, customdata=piv_d.values,
            colorscale="RdYlGn", zmid=meta["win_rate"] * 100,
            hovertemplate="%{y}<br>%{x}<br>" + t("Tỷ lệ thắng", "Win rate") + ": %{z:.0f}%<br>"
                          + t("Số deal", "Deals") + ": %{customdata}<extra></extra>",
            colorbar=dict(title="%")))
        fig.update_layout(height=650, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader(t("Sự khác biệt có thật không?", "Are the differences real?"))
        by_agent = cs.groupby("sales_agent")[["wins", "deals"]].sum()
        by_prod = cs.groupby("product")[["wins", "deals"]].sum()
        p_agent = chi2_contingency(np.c_[by_agent["wins"], by_agent["deals"] - by_agent["wins"]])[1]
        p_prod = chi2_contingency(np.c_[by_prod["wins"], by_prod["deals"] - by_prod["wins"]])[1]
        m1, m2 = st.columns(2)
        m1.metric(t("p-value giữa nhân viên", "p-value across reps"), f"{p_agent:.2f}")
        m2.metric(t("p-value giữa sản phẩm", "p-value across products"), f"{p_prod:.2f}")
        st.info(t("p-value lớn hơn 0,05 nghĩa là chênh lệch tỷ lệ thắng nằm trong mức dao động ngẫu nhiên: "
                  "chưa có bằng chứng rằng nhân viên hay sản phẩm khác nhau thật sự.",
                  "A p-value above 0.05 means win-rate gaps are within random fluctuation: "
                  "no evidence that reps or products truly differ."))
        pv = od.groupby("product").agg(deals=("sales_price", "size"), value=("sales_price", "sum")).reset_index()
        figb = px.bar(pv.sort_values("value"), x="value", y="product", orientation="h", text="deals",
                      labels={"value": t("Giá trị phễu mở ($)", "Open pipeline value ($)"), "product": ""},
                      title=t("Giá trị phễu mở theo sản phẩm (nhãn = số deal)", "Open pipeline by product (label = deals)"))
        figb.update_layout(height=380, margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(figb, width="stretch")

# ----------------------------------------------------------------------------
# TAB 2: TẦNG 1
# ----------------------------------------------------------------------------
with tab2:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("AUC (test)", f"{meta['test_auc']:.3f}", help=t("0,5 = đoán mò", "0.5 = random guess"))
    c2.metric("Brier (test)", f"{meta['test_brier']:.4f}",
              delta=f"{meta['test_brier'] - meta['const_brier']:+.4f} vs {t('luôn đoán tỷ lệ gốc', 'constant baseline')}",
              delta_color="inverse")
    c3.metric(t("P trung bình (deal mở)", "Mean P (open deals)"), f"{od['P_current'].mean()*100:.1f}%")
    c4.metric(t("Doanh thu kỳ vọng hiện tại", "Current expected revenue"), f"${od['EV_current'].sum():,.0f}")
    st.warning(t(
        "**Đọc kết quả trung thực:** trên tập kiểm tra theo thời gian, mô hình không tốt hơn việc luôn đoán tỷ lệ thắng gốc. "
        "Hiệu chuẩn kéo mọi xác suất về quanh mức trung bình, nên doanh thu kỳ vọng chủ yếu do **giá deal** quyết định.",
        "**Honest reading:** on the time-based test set the model does not beat always predicting the base win rate. "
        "Calibration pulls every probability toward the average, so expected revenue is driven mainly by **deal price**."))
    left, right = st.columns(2)
    with left:
        fig = px.histogram(od, x="P_current", nbins=40,
                           labels={"P_current": t("Xác suất thắng dự báo", "Predicted win probability")},
                           title=t("Phân phối xác suất dự báo của deal mở", "Predicted win probability, open deals"))
        fig.update_layout(height=380, margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig, width="stretch")
    with right:
        ev_p = od.groupby("product")["EV_current"].sum().reset_index()
        fig = px.pie(ev_p, values="EV_current", names="product", hole=0.45,
                     title=t("Cơ cấu doanh thu kỳ vọng theo sản phẩm", "Expected revenue by product"))
        fig.update_layout(height=380, margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig, width="stretch")
    st.subheader(t("15 deal có doanh thu kỳ vọng cao nhất", "Top 15 deals by expected revenue"))
    top15 = od.nlargest(15, "EV_current")[["opportunity_id", "product", "account", "sales_agent",
                                            "sales_price", "P_current", "EV_current"]].copy()
    top15.columns = [t("Mã deal", "Deal ID"), t("Sản phẩm", "Product"), t("Khách hàng", "Account"),
                     t("Người phụ trách", "Current rep"), t("Giá ($)", "Price ($)"),
                     t("Xác suất", "Win prob."), t("Doanh thu kỳ vọng ($)", "Expected revenue ($)")]
    st.dataframe(top15, width="stretch", hide_index=True)

# ----------------------------------------------------------------------------
# TAB 3: TẦNG 2
# ----------------------------------------------------------------------------
with tab3:
    if forced and forced[0][1] in absent:
        st.error(t("Nhân viên được khóa cứng đang nghỉ phép. Hãy chọn người khác.",
                   "The locked rep is marked unavailable. Choose another rep."))
        st.stop()
    with st.spinner(t("Đang giải bài toán MILP...", "Solving the MILP...")):
        x = run_milp(cap, absent, forced)
    if x is None:
        st.error(t("Không tìm được phương án khả thi. Hãy tăng công suất hoặc bỏ khóa cứng.",
                   "No feasible solution. Increase capacity or remove the override."))
        st.stop()

    assigned = x.sum(1) == 1
    opt = float((x * EV).sum())
    active = [j for j in range(k) if j not in absent]
    evc = od["EV_current"].values

    # --- Baselines (cùng công suất, người nghỉ không làm việc) ---
    b_random = sum(min(cap, int((cur == j).sum())) * evc[cur == j].mean() for j in active if (cur == j).sum() > 0)
    b_topown = sum(np.sort(evc[cur == j])[::-1][:cap].sum() for j in active)
    sel = np.where(assigned)[0]
    same_set_random = float((price[sel] * P[np.ix_(sel, active)].mean(1)).sum()) if len(sel) else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(t("Deal được giao", "Deals assigned"), f"{int(x.sum()):,} / {n:,}")
    m2.metric(t("Doanh thu kỳ vọng (MILP)", "Expected revenue (MILP)"), f"${opt:,.0f}")
    m3.metric(t("So với giữ người cũ, làm deal giá cao nhất", "vs keep owner, best own deals"),
              f"{(opt / b_topown - 1) * 100:+.1f}%")
    m4.metric(t("Riêng phần ghép đúng người", "Matching-only gain"),
              f"{(opt / same_set_random - 1) * 100:+.2f}%" if same_set_random else "n/a")

    left, right = st.columns(2)
    with left:
        comp = pd.DataFrame({
            "name": [t("Giữ người cũ, chọn deal ngẫu nhiên", "Keep owner, random deals"),
                     t("Giữ người cũ, chọn deal giá cao nhất", "Keep owner, best own deals"),
                     t("Cùng tập deal của MILP, chia ngẫu nhiên", "MILP's deal set, random assignment"),
                     t("MILP (chọn deal + chọn người)", "MILP (deals + reps)")],
            "ev": [b_random, b_topown, same_set_random, opt]})
        fig = px.bar(comp, x="ev", y="name", orientation="h", text_auto=",.0f",
                     labels={"ev": t("Doanh thu kỳ vọng ($)", "Expected revenue ($)"), "name": ""},
                     title=t("So sánh phương án (cùng công suất)", "Strategy comparison (same capacity)"))
        fig.update_layout(height=360, margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig, width="stretch")
        st.caption(t("Phần lớn mức tăng đến từ **chọn deal giá trị cao**; phần ghép đúng người rất nhỏ.",
                     "Most of the gain comes from **choosing high-value deals**; the matching part is tiny."))
    with right:
        per_agent = pd.DataFrame({"agent": agents, "deals": x.sum(0), "ev": (x * EV).sum(0)})
        fig = px.bar(per_agent.sort_values("ev", ascending=False), x="agent", y="ev",
                     hover_data=["deals"],
                     labels={"agent": "", "ev": t("Doanh thu kỳ vọng ($)", "Expected revenue ($)")},
                     title=t("Doanh thu kỳ vọng được giao cho từng nhân viên", "Expected revenue assigned per rep"))
        fig.update_layout(height=360, margin=dict(l=0, r=0, t=40, b=0), xaxis_tickangle=-60)
        st.plotly_chart(fig, width="stretch")

    with st.expander(t("🧪 Ghép đúng người có thật không? (kiểm tra xáo trộn nhãn)",
                       "🧪 Is rep matching real? (label-shuffling test)")):
        runs = meta["placebo_runs"]
        figp = go.Figure(go.Bar(x=[f"{t('Xáo', 'Shuffle')} {i+1}" for i in range(len(runs))], y=runs,
                                name=t("Dữ liệu bị xáo nhãn", "Shuffled labels")))
        figp.add_hline(y=meta["placebo_real"], line_color="red",
                       annotation_text=t(f"Dữ liệu thật: {meta['placebo_real']:.2f}%",
                                         f"Real data: {meta['placebo_real']:.2f}%"))
        figp.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0),
                           yaxis_title=t("Mức tăng do ghép người (%)", "Matching gain (%)"))
        st.plotly_chart(figp, width="stretch")
        more = sum(r > meta["placebo_real"] for r in runs)
        st.write(t(f"Dữ liệu thật thấp hơn **{more}/{len(runs)}** lần xáo trộn ngẫu nhiên, nên khoản tăng do ghép người "
                   "không phân biệt được với nhiễu.",
                   f"Real data is below **{more}/{len(runs)}** shuffled runs, so the matching gain is indistinguishable from noise."))

    st.subheader(t("📋 Bảng phân công khuyến nghị", "📋 Recommended assignment"))
    ii, jj = np.where(x == 1)
    out = pd.DataFrame({
        t("Mã deal", "Deal ID"): od["opportunity_id"].values[ii],
        t("Sản phẩm", "Product"): od["product"].values[ii],
        t("Khách hàng", "Account"): od["account"].values[ii],
        t("Giá ($)", "Price ($)"): price[ii],
        t("Người hiện tại", "Current rep"): od["sales_agent"].values[ii],
        t("Người đề xuất", "Recommended rep"): np.array(agents)[jj],
        t("Xác suất thắng", "Win prob."): P[ii, jj].round(3),
        t("Doanh thu kỳ vọng ($)", "Expected revenue ($)"): EV[ii, jj].round(2),
    }).sort_values(t("Doanh thu kỳ vọng ($)", "Expected revenue ($)"), ascending=False)
    st.dataframe(out, width="stretch", hide_index=True)
    st.download_button(t("📥 Tải bảng phân công (CSV)", "📥 Download assignment (CSV)"),
                       out.to_csv(index=False).encode("utf-8-sig"), "DSS_assignment.csv", "text/csv")
