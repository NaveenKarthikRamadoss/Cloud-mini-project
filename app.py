import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Data Visualization Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Interactive Data Visualization Dashboard")
st.markdown("Upload your own CSV **or** explore a built-in sample dataset.")

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.header("⚙️ Settings")
data_source = st.sidebar.radio("Data Source", ["Sample Dataset", "Upload CSV"])

dataset_choice = None
df = None

# ── Data loading ──────────────────────────────────────────────────────────────
if data_source == "Sample Dataset":
    dataset_choice = st.sidebar.selectbox(
        "Choose a sample dataset",
        ["Iris", "Global Sales", "Stock Prices"]
    )

    if dataset_choice == "Iris":
        try:
            from sklearn.datasets import load_iris
        except ImportError:
            st.error("scikit-learn is not installed. Please add it to requirements.txt.")
            st.stop()
        iris = load_iris(as_frame=True)
        df = iris.frame
        df["species"] = df["target"].map(
            {0: "setosa", 1: "versicolor", 2: "virginica"}
        )
        df.drop(columns=["target"], inplace=True)

    elif dataset_choice == "Global Sales":
        np.random.seed(42)
        regions = ["North America", "Europe", "Asia", "South America", "Africa"]
        df = pd.DataFrame({
            "Region":   np.random.choice(regions, 200),
            "Month":    np.random.choice(pd.date_range("2023-01", periods=12, freq="ME").strftime("%b"), 200),
            "Sales":    np.random.randint(10_000, 100_000, 200),
            "Profit":   np.random.randint(1_000, 30_000, 200),
            "Units":    np.random.randint(50, 500, 200),
        })

    elif dataset_choice == "Stock Prices":
        dates = pd.date_range("2023-01-01", periods=250, freq="B")
        stocks = ["AAPL", "GOOG", "MSFT", "AMZN"]
        rows = []
        for s in stocks:
            price = 100 + np.random.randn(250).cumsum()
            rows.append(pd.DataFrame({"Date": dates, "Stock": s, "Price": price}))
        df = pd.concat(rows, ignore_index=True)

else:
    uploaded = st.sidebar.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded:
        df = pd.read_csv(uploaded)
        st.sidebar.success(f"Loaded {len(df):,} rows × {len(df.columns)} columns")
    else:
        st.info("👈 Please upload a CSV file to get started.")
        st.stop()

# ── Dataset preview ───────────────────────────────────────────────────────────
st.subheader("🔍 Dataset Preview")
c1, c2, c3 = st.columns(3)
c1.metric("Rows", f"{len(df):,}")
c2.metric("Columns", len(df.columns))
c3.metric("Missing values", int(df.isnull().sum().sum()))

with st.expander("Show raw data"):
    st.dataframe(df, use_container_width=True)

st.markdown("---")

# ── Chart section ─────────────────────────────────────────────────────────────
num_cols = df.select_dtypes(include=np.number).columns.tolist()
cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

chart_type = st.sidebar.selectbox(
    "Chart type",
    ["Bar Chart", "Line Chart", "Scatter Plot", "Pie / Donut", "Histogram", "Box Plot", "Heatmap (correlation)"]
)

st.subheader(f"📈 {chart_type}")

# ── Bar Chart ─────────────────────────────────────────────────────────────────
if chart_type == "Bar Chart":
    if not cat_cols or not num_cols:
        st.warning("Need at least one categorical and one numeric column.")
    else:
        x = st.selectbox("X axis (category)", cat_cols)
        y = st.selectbox("Y axis (numeric)", num_cols)
        color = st.selectbox("Color by", ["None"] + cat_cols)
        agg = st.selectbox("Aggregation", ["sum", "mean", "count", "max", "min"])
        grp = df.groupby(x)[y].agg(agg).reset_index() if color == "None" else df
        fig = px.bar(
            grp if color == "None" else df,
            x=x, y=y,
            color=None if color == "None" else color,
            barmode="group",
            template="plotly_white",
            title=f"{agg.title()} of {y} by {x}"
        )
        st.plotly_chart(fig, use_container_width=True)

# ── Line Chart ────────────────────────────────────────────────────────────────
elif chart_type == "Line Chart":
    all_cols = df.columns.tolist()
    x = st.selectbox("X axis", all_cols)
    y = st.multiselect("Y axis (pick one or more numeric columns)", num_cols, default=num_cols[:1])
    color = st.selectbox("Color / group by", ["None"] + cat_cols)
    if not y:
        st.warning("Select at least one Y column.")
    else:
        fig = px.line(
            df, x=x, y=y,
            color=None if color == "None" else color,
            template="plotly_white",
            title=f"Line chart: {', '.join(y)} over {x}"
        )
        st.plotly_chart(fig, use_container_width=True)

# ── Scatter Plot ──────────────────────────────────────────────────────────────
elif chart_type == "Scatter Plot":
    if len(num_cols) < 2:
        st.warning("Need at least two numeric columns.")
    else:
        x = st.selectbox("X axis", num_cols)
        y = st.selectbox("Y axis", [c for c in num_cols if c != x])
        color = st.selectbox("Color by", ["None"] + cat_cols + num_cols)
        size  = st.selectbox("Size by",  ["None"] + num_cols)
        fig = px.scatter(
            df, x=x, y=y,
            color=None if color == "None" else color,
            size=None  if size  == "None" else size,
            hover_data=df.columns.tolist(),
            template="plotly_white",
            title=f"{y} vs {x}"
        )
        st.plotly_chart(fig, use_container_width=True)

# ── Pie / Donut ───────────────────────────────────────────────────────────────
elif chart_type == "Pie / Donut":
    if not cat_cols or not num_cols:
        st.warning("Need at least one categorical and one numeric column.")
    else:
        names = st.selectbox("Labels", cat_cols)
        values = st.selectbox("Values", num_cols)
        donut = st.checkbox("Donut style", value=True)
        fig = px.pie(
            df, names=names, values=values,
            hole=0.4 if donut else 0,
            template="plotly_white",
            title=f"{values} by {names}"
        )
        st.plotly_chart(fig, use_container_width=True)

# ── Histogram ─────────────────────────────────────────────────────────────────
elif chart_type == "Histogram":
    if not num_cols:
        st.warning("Need at least one numeric column.")
    else:
        col = st.selectbox("Column", num_cols)
        bins = st.slider("Number of bins", 5, 100, 30)
        color = st.selectbox("Color by", ["None"] + cat_cols)
        fig = px.histogram(
            df, x=col, nbins=bins,
            color=None if color == "None" else color,
            template="plotly_white",
            title=f"Distribution of {col}"
        )
        st.plotly_chart(fig, use_container_width=True)

# ── Box Plot ──────────────────────────────────────────────────────────────────
elif chart_type == "Box Plot":
    if not num_cols:
        st.warning("Need at least one numeric column.")
    else:
        y = st.selectbox("Y axis (numeric)", num_cols)
        x = st.selectbox("X axis (group by)", ["None"] + cat_cols)
        fig = px.box(
            df, y=y,
            x=None if x == "None" else x,
            template="plotly_white",
            title=f"Box plot of {y}" + (f" by {x}" if x != "None" else "")
        )
        st.plotly_chart(fig, use_container_width=True)

# ── Heatmap (correlation) ─────────────────────────────────────────────────────
elif chart_type == "Heatmap (correlation)":
    if len(num_cols) < 2:
        st.warning("Need at least two numeric columns for a correlation heatmap.")
    else:
        corr = df[num_cols].corr().round(2)
        fig = go.Figure(go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.index,
            colorscale="RdBu",
            zmid=0,
            text=corr.values,
            texttemplate="%{text}",
        ))
        fig.update_layout(
            title="Correlation Heatmap",
            template="plotly_white",
            width=700, height=600
        )
        st.plotly_chart(fig, use_container_width=True)

# ── Summary stats ─────────────────────────────────────────────────────────────
st.markdown("---")
with st.expander("📋 Summary Statistics"):
    st.dataframe(df[num_cols].describe().T.style.background_gradient(cmap="Blues"), use_container_width=True)

st.caption("Built with ❤️ using Streamlit + Plotly")
