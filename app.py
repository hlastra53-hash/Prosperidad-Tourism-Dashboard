import io
from datetime import datetime
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Prosperidad Tourism | Decision Support",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Visual theme ---
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root { --forest:#173f35; --leaf:#2f765d; --mint:#eaf3ed; --sand:#f5f2e9; --ink:#1c3029; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background: #f6f8f5; color:var(--ink); }
.block-container { padding-top:1.6rem; padding-bottom:2.4rem; max-width:1450px; }
[data-testid="stSidebar"] { background: #173f35; }
[data-testid="stSidebar"] * { color:#f4f8f3 !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { padding: .38rem .25rem; }
[data-testid="stSidebar"] hr { border-color:rgba(255,255,255,.18); }
h1,h2,h3 { font-family:'Manrope',sans-serif !important; color:#173f35; letter-spacing:-.025em; }
h1 { font-weight:800 !important; }
h2 { font-weight:700 !important; }
p, label, span { color:inherit; }
div[data-testid="stMetric"] { background:white; border:1px solid #e3eae3; border-radius:16px; padding:16px 18px; box-shadow:0 3px 12px rgba(25,60,45,.04); }
div[data-testid="stMetric"] label { color:#60746a !important; font-size:.82rem; }
div[data-testid="stMetric"] [data-testid="stMetricValue"] { color:#173f35; font-family:'Manrope',sans-serif; font-weight:800; }
.stButton button, .stDownloadButton button { background:#2f765d; color:white; border:0; border-radius:10px; font-weight:600; }
.stButton button:hover, .stDownloadButton button:hover { background:#245e4a; color:white; border:0; }
div[data-testid="stDataFrame"] { border:1px solid #e2e9e2; border-radius:12px; overflow:hidden; }
div[data-testid="stAlert"] { border-radius:12px; }
div[data-testid="stTabs"] button { font-weight:600; }
.small-muted { color:#6d8076; font-size:.88rem; }
.eyebrow { color:#5d806d; text-transform:uppercase; letter-spacing:.13em; font-size:.72rem; font-weight:700; }
.hero {
  border-radius:22px; padding:30px 34px; color:#fff;
  background:linear-gradient(100deg,rgba(13,47,38,.94),rgba(24,75,55,.76)),
  url('https://images.unsplash.com/photo-1470770841072-f978cf4d019e?auto=format&fit=crop&w=1800&q=85');
  background-size:cover; background-position:center 52%;
  min-height:190px; margin-bottom:22px; display:flex; flex-direction:column; justify-content:center;
}
.hero h1 { color:#fff !important; font-size:2.05rem; margin:4px 0 8px 0; }
.hero p { color:#e8f2eb; max-width:760px; margin:0; }
.hero .eyebrow { color:#c8dfce; }
.section-head { display:flex; align-items:center; gap:10px; margin:22px 0 10px 0; }
.section-head h3 { margin:0; }
.info-card { background:white; border:1px solid #e3eae3; border-radius:15px; padding:17px 19px; height:100%; }
.info-card h4 { color:#214f3d; font-family:'Manrope',sans-serif; margin:0 0 8px 0; font-size:1rem; }
.info-card p { color:#60746a; margin:0; font-size:.9rem; }
.pill { display:inline-block; background:#e5f1e8; color:#285b43; border-radius:99px; padding:5px 10px; font-size:.74rem; font-weight:700; }
div[data-testid="stVerticalBlockBorderWrapper"] { border-color:#e3eae3 !important; border-radius:16px !important; }
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)

DATA_PATH = "data/sample_tourism_visitors_simulated.csv"
REQUIRED = ["Record_ID", "Destination", "Year", "Month", "Period", "Visitor_Count"]

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["Period_Date"] = pd.to_datetime(df["Period"] + "-01", errors="coerce")
    return df

def forecast_models(series, horizon=6):
    y = pd.Series(series, dtype=float).dropna().reset_index(drop=True)
    if len(y) < 24:
        return None, "At least 24 monthly observations are recommended for this demonstration."
    test_n = min(12, max(3, len(y)//5))
    train, test = y.iloc[:-test_n], y.iloc[-test_n:]
    metrics, future = {}, {}
    def score(actual, predicted):
        actual = np.asarray(actual, dtype=float)
        predicted = np.asarray(predicted, dtype=float)
        mape = np.nanmean(np.abs((actual-predicted)/np.where(actual==0, np.nan, actual))) * 100
        return {"MAE":np.mean(np.abs(actual-predicted)),
                "RMSE":np.sqrt(np.mean((actual-predicted)**2)), "MAPE (%)":mape}
    metrics["Naive"] = score(test, np.repeat(train.iloc[-1], len(test)))
    metrics["Moving Average (3-month)"] = score(test, np.repeat(train.tail(3).mean(), len(test)))
    future["Naive"] = np.repeat(y.iloc[-1], horizon)
    future["Moving Average (3-month)"] = np.repeat(y.tail(3).mean(), horizon)
    try:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        fit = ExponentialSmoothing(train, trend="add", seasonal="add", seasonal_periods=12,
                                   initialization_method="estimated").fit(optimized=True)
        metrics["Holt-Winters"] = score(test, fit.forecast(test_n))
        fit_all = ExponentialSmoothing(y, trend="add", seasonal="add", seasonal_periods=12,
                                       initialization_method="estimated").fit(optimized=True)
        future["Holt-Winters"] = np.asarray(fit_all.forecast(horizon))
    except Exception:
        metrics["Holt-Winters"] = None
    try:
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        fit = SARIMAX(train, order=(1,1,1), seasonal_order=(1,1,0,12),
                      enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
        metrics["SARIMA"] = score(test, fit.forecast(test_n))
        fit_all = SARIMAX(y, order=(1,1,1), seasonal_order=(1,1,0,12),
                          enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
        future["SARIMA"] = np.asarray(fit_all.forecast(horizon))
    except Exception:
        metrics["SARIMA"] = None
    return {"metrics":metrics, "future":future, "test_n":test_n}, None

def chart_layout(fig):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans", color="#385348"),
        margin=dict(l=12,r=12,t=48,b=12),
        legend_title_text="", hoverlabel=dict(bgcolor="white")
    )
    fig.update_xaxes(showgrid=False, linecolor="#dce6dd")
    fig.update_yaxes(gridcolor="#e8eee8", zeroline=False)
    return fig

try:
    data = load_data()
except Exception as exc:
    st.error(f"Unable to load dataset: {exc}")
    st.stop()

with st.sidebar:
    st.markdown("<div style='font-size:2rem'>🌿</div><div style='font-family:Manrope;font-size:1.15rem;font-weight:800;line-height:1.2'>PROSPERIDAD<br>TOURISM</div><div style='color:#c5d9cc;font-size:.76rem;margin-top:6px'>DECISION SUPPORT SYSTEM</div>", unsafe_allow_html=True)
    st.divider()
    module = st.radio("DASHBOARD MODULES", [
        "1  Data Exploration",
        "2  Data Mining Analysis",
        "3  Interactive Visualization",
        "4  Interpretation & Insights",
        "5  Decision Support",
        "6  Reporting",
    ], label_visibility="visible")
    st.divider()
    st.markdown("**FILTER DATA**")
    dests = sorted(data["Destination"].unique())
    dest_filter = st.selectbox("Tourist destination", ["All destinations"] + dests)
    years = sorted(data["Year"].unique().tolist())
    year_filter = st.selectbox("Year", ["All years"] + years)
    st.markdown("<div style='margin-top:18px;color:#c5d9cc;font-size:.75rem'>CAPSTONE PROJECT 1<br>Prototype version 1.0</div>", unsafe_allow_html=True)

view = data.copy()
if dest_filter != "All destinations":
    view = view[view["Destination"] == dest_filter]
if year_filter != "All years":
    view = view[view["Year"] == year_filter]

st.markdown("""
<div class="hero">
  <div class="eyebrow">LOCAL TOURISM ANALYTICS • AGUSAN DEL SUR</div>
  <h1>Tourism Decision Support Dashboard</h1>
  <p>Visitor pattern analysis and time-series forecasting for selected tourist destinations in Prosperidad, Agusan del Sur.</p>
</div>
""", unsafe_allow_html=True)
st.warning("DEMONSTRATION DATA ONLY — all visitor counts in this prototype are simulated, not official records.")

# Overview strip
total = int(view["Visitor_Count"].sum()) if len(view) else 0
avg = float(view["Visitor_Count"].mean()) if len(view) else 0
top = view.groupby("Destination")["Visitor_Count"].sum().idxmax() if len(view) else "—"
k1,k2,k3,k4 = st.columns(4)
k1.metric("Total visitor count", f"{total:,}")
k2.metric("Monthly records", f"{len(view):,}")
k3.metric("Destinations covered", f"{view['Destination'].nunique()}")
k4.metric("Average per record", f"{avg:,.1f}")
st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

if module.startswith("1"):
    st.markdown("<div class='eyebrow'>MODULE 01</div>", unsafe_allow_html=True)
    st.header("Data Exploration")
    st.write("Review the dataset structure, visitor-count distribution, summary statistics, and data completeness.")
    left,right = st.columns([1.15,1])
    with left:
        st.subheader("Dataset preview")
        st.dataframe(view[REQUIRED].head(15), use_container_width=True, hide_index=True)
    with right:
        st.subheader("Visitor count summary")
        st.dataframe(view["Visitor_Count"].describe().rename("Value").round(2), use_container_width=True)
    a,b = st.columns(2)
    with a:
        fig = px.histogram(view, x="Visitor_Count", color="Destination", nbins=18,
                           title="Distribution of monthly visitor counts", barmode="overlay", opacity=.8)
        st.plotly_chart(chart_layout(fig), use_container_width=True)
    with b:
        miss = view[REQUIRED].isna().sum().rename("Missing values").to_frame()
        miss["Missing (%)"] = (miss["Missing values"]/max(len(view),1)*100).round(2)
        st.subheader("Data completeness")
        st.dataframe(miss, use_container_width=True)
        st.caption("Missing-value checks are calculated from the currently filtered records.")

elif module.startswith("2"):
    st.markdown("<div class='eyebrow'>MODULE 02</div>", unsafe_allow_html=True)
    st.header("Data Mining Analysis")
    st.write("Evaluate time-series forecasting methods using chronological training and testing data.")
    target = dest_filter if dest_filter != "All destinations" else dests[0]
    st.info(f"Forecasting demonstration destination: **{target}**. Choose a destination in the sidebar to change it.")
    s = data[data["Destination"]==target].sort_values("Period_Date")
    result,err = forecast_models(s["Visitor_Count"])
    if err:
        st.error(err)
    else:
        metric_rows=[]
        for model,vals in result["metrics"].items():
            if vals is None:
                metric_rows.append({"Model":model,"MAE":"Not available","RMSE":"Not available","MAPE (%)":"Not available"})
            else:
                metric_rows.append({"Model":model,**{k:round(float(v),2) for k,v in vals.items()}})
        st.subheader("Model performance comparison")
        st.caption(f"Chronological holdout: last {result['test_n']} months. Lower error values indicate better holdout performance.")
        st.dataframe(pd.DataFrame(metric_rows), use_container_width=True, hide_index=True)
        valid=[(m,v) for m,v in result["metrics"].items() if v is not None]
        if valid:
            best=min(valid,key=lambda x:x[1]["RMSE"])
            st.success(f"Lowest RMSE in this simulated demonstration: {best[0]} ({best[1]['RMSE']:.2f}). Final model selection must use validated actual records.")
        last=s["Period_Date"].max()
        dates=pd.date_range(last+pd.offsets.MonthBegin(1),periods=6,freq="MS")
        frows=[]
        for model,values in result["future"].items():
            for dt,val in zip(dates,values):
                frows.append({"Model":model,"Period":dt.strftime("%Y-%m"),"Forecast visitors":max(0,round(float(val)))})
        fdf=pd.DataFrame(frows)
        st.subheader("Six-month forecast comparison")
        st.plotly_chart(chart_layout(px.line(fdf,x="Period",y="Forecast visitors",color="Model",markers=True)),use_container_width=True)
        st.dataframe(fdf,use_container_width=True,hide_index=True)

elif module.startswith("3"):
    st.markdown("<div class='eyebrow'>MODULE 03</div>", unsafe_allow_html=True)
    st.header("Interactive Visualization")
    st.write("Explore monthly trends and compare destinations using the sidebar filters.")
    monthly=view.groupby(["Period","Period_Date"],as_index=False)["Visitor_Count"].sum().sort_values("Period_Date")
    bydest=view.groupby("Destination",as_index=False)["Visitor_Count"].sum().sort_values("Visitor_Count",ascending=False)
    yearly=view.groupby(["Year","Destination"],as_index=False)["Visitor_Count"].sum()
    l,r=st.columns([1.4,1])
    with l:
        st.plotly_chart(chart_layout(px.line(monthly,x="Period_Date",y="Visitor_Count",markers=True,title="Monthly visitor trend")),use_container_width=True)
    with r:
        st.plotly_chart(chart_layout(px.bar(bydest,x="Visitor_Count",y="Destination",orientation="h",title="Destination comparison")),use_container_width=True)
    st.plotly_chart(chart_layout(px.bar(yearly,x="Year",y="Visitor_Count",color="Destination",barmode="group",title="Yearly visitor comparison")),use_container_width=True)

elif module.startswith("4"):
    st.markdown("<div class='eyebrow'>MODULE 04</div>", unsafe_allow_html=True)
    st.header("Interpretation & Insights")
    st.write("Turn calculated patterns into understandable findings. The statements below describe the simulated sample only.")
    if len(view):
        sums=view.groupby("Destination")["Visitor_Count"].sum().sort_values(ascending=False)
        m1,m2=st.columns(2)
        with m1:
            st.markdown(f"<div class='info-card'><div class='eyebrow'>HIGHEST TOTAL IN FILTER</div><h4>{sums.index[0]}</h4><p>{int(sums.iloc[0]):,} visitor-count units in the selected sample.</p></div>",unsafe_allow_html=True)
        with m2:
            st.markdown(f"<div class='info-card'><div class='eyebrow'>AVERAGE PER MONTHLY RECORD</div><h4>{view['Visitor_Count'].mean():,.1f}</h4><p>Average visitor count across the selected records.</p></div>",unsafe_allow_html=True)
        month_avg=view.groupby("Month")["Visitor_Count"].mean().sort_values(ascending=False)
        if len(month_avg):
            st.markdown(f"**Highest average month in current sample:** {month_avg.index[0]} ({month_avg.iloc[0]:.1f}).")
        st.caption("Do not treat these sample insights as actual seasonal patterns or official tourism findings.")

elif module.startswith("5"):
    st.markdown("<div class='eyebrow'>MODULE 05</div>", unsafe_allow_html=True)
    st.header("Decision Support")
    st.write("Connect analytical signals with possible tourism management actions.")
    st.subheader("Priority indicators")
    c1,c2,c3=st.columns(3)
    with c1:
        st.markdown("<div class='info-card'><h4>Visitor volume</h4><p>Monitor forecast increases and unusual changes in monthly visitor counts.</p></div>",unsafe_allow_html=True)
    with c2:
        st.markdown("<div class='info-card'><h4>Destination differences</h4><p>Compare visitor volume to identify where site-specific support may be needed.</p></div>",unsafe_allow_html=True)
    with c3:
        st.markdown("<div class='info-card'><h4>Data quality</h4><p>Check missing or inconsistent records before relying on model results.</p></div>",unsafe_allow_html=True)
    st.subheader("Example management response guide")
    actions=pd.DataFrame([
        ["Forecasted visitor increase","Review staffing, visitor flow, sanitation, and safety readiness."],
        ["Forecasted visitor decrease","Consider information campaigns or destination promotion based on local priorities."],
        ["Large destination differences","Review site-specific needs and possible resource allocation."],
        ["Incomplete monthly records","Improve recording and validation procedures before using forecasts."]
    ],columns=["Analytical signal","Possible management action"])
    st.dataframe(actions,use_container_width=True,hide_index=True)
    st.info("These are proposed decision-support examples. The Municipal Tourism Office should validate findings and approve any intervention using official records.")

elif module.startswith("6"):
    st.markdown("<div class='eyebrow'>MODULE 06</div>", unsafe_allow_html=True)
    st.header("Reporting")
    st.write("Prepare downloadable records and a concise summary for decision-makers.")
    csv_bytes=view[REQUIRED].to_csv(index=False).encode("utf-8")
    summary=[
        "PROSPERIDAD TOURISM DASHBOARD — DEMONSTRATION REPORT",
        "NOTICE: The dataset is simulated and is not official visitor data.",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"Destination filter: {dest_filter}",
        f"Year filter: {year_filter}",
        f"Records included: {len(view)}",
        f"Total visitor count: {total:,}",
        f"Destinations represented: {view['Destination'].nunique()}",
        "",
        "Use this report only to demonstrate the prototype. Replace the sample CSV with authorized, validated tourism records before drawing real conclusions."
    ]
    col1,col2=st.columns(2)
    with col1:
        st.download_button("↓ Download filtered CSV",csv_bytes,"prosperidad_tourism_records.csv","text/csv",use_container_width=True)
    with col2:
        st.download_button("↓ Download summary report", "\n".join(summary).encode("utf-8"),
                           "prosperidad_tourism_summary.txt","text/plain",use_container_width=True)
    st.subheader("Report preview")
    st.code("\n".join(summary),language="text")

st.markdown("<hr><div class='small-muted'>Prosperidad Tourism Decision Support Dashboard • Capstone Project 1 prototype • Sample data is simulated.</div>",unsafe_allow_html=True)
