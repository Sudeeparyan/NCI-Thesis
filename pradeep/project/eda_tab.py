"""
EDA & Dataset Analysis Tab — MarketInsight
===========================================
Downloads a multi-stock dataset ONCE, caches it locally,
then performs EDA + 4-model comparison.
"""

import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import xgboost as xgb
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from scipy import stats
import yfinance as yf

# ── Constants ─────────────────────────────────────────────────────────────────
_DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
_DATASET_PATH = os.path.join(_DATA_DIR, "market_dataset.csv")
_TICKERS = ["AAPL", "TSLA", "JPM", "AMZN", "NVDA"]
_PERIOD = "2y"


# ── Dataset download / cache ─────────────────────────────────────────────────
def _download_dataset() -> pd.DataFrame:
    """Download once, save to data/market_dataset.csv. Reuse if exists."""
    os.makedirs(_DATA_DIR, exist_ok=True)
    if os.path.exists(_DATASET_PATH):
        df = pd.read_csv(_DATASET_PATH, parse_dates=["Date"])
        return df

    frames = []
    for t in _TICKERS:
        raw = yf.Ticker(t).history(period=_PERIOD)
        if raw.empty:
            continue
        raw = raw.reset_index()
        raw["Ticker"] = t
        raw = raw[["Date", "Open", "High", "Low", "Close", "Volume", "Ticker"]]
        frames.append(raw)

    df = pd.concat(frames, ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
    df.to_csv(_DATASET_PATH, index=False)
    return df


# ── Shared feature builder (same 21 features as app.py) ──────────────────────
def _build_features(close, volume=None) -> pd.DataFrame:
    c = pd.Series(np.array(close, dtype=float))
    n = len(c)
    v = pd.Series(
        np.array(volume, dtype=float) if volume is not None else np.full(n, 1_000_000.0)
    )
    df = pd.DataFrame(index=c.index)

    for lag in [1, 2, 3, 5, 10, 20]:
        df[f"ret_{lag}d"] = c.pct_change(lag).fillna(0).clip(-0.5, 0.5)

    ma5 = c.rolling(5, min_periods=1).mean()
    ma20 = c.rolling(20, min_periods=1).mean()
    ma50 = c.rolling(50, min_periods=1).mean()
    df["price_ma5"] = (c / ma5).replace([np.inf, -np.inf], 1.0)
    df["price_ma20"] = (c / ma20).replace([np.inf, -np.inf], 1.0)
    df["price_ma50"] = (c / ma50).replace([np.inf, -np.inf], 1.0)
    df["ma5_ma20"] = (ma5 / ma20).replace([np.inf, -np.inf], 1.0)
    df["ma20_ma50"] = (ma20 / ma50).replace([np.inf, -np.inf], 1.0)

    delta = c.diff()
    gain = delta.where(delta > 0, 0.0).rolling(14, min_periods=1).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14, min_periods=1).mean()
    rs = gain / loss.replace(0, 1e-10)
    df["rsi"] = (100.0 - 100.0 / (1.0 + rs)) / 100.0

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    macd_sig = macd_line.ewm(span=9, adjust=False).mean()
    safe_c = c.replace(0, 1e-10)
    df["macd_ratio"] = (macd_line / safe_c).clip(-0.2, 0.2)
    df["macd_hist_ratio"] = ((macd_line - macd_sig) / safe_c).clip(-0.1, 0.1)

    bb_mid = c.rolling(20, min_periods=1).mean()
    bb_std = c.rolling(20, min_periods=1).std(ddof=0).fillna(0)
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std
    bb_range = (bb_upper - bb_lower).replace(0, 1.0)
    df["bb_pos"] = ((c - bb_lower) / bb_range).clip(0, 1)
    df["bb_width"] = (bb_std / bb_mid.replace(0, 1e-10)).clip(0, 0.5)

    pct_ret = c.pct_change().fillna(0)
    df["vol_10d"] = pct_ret.rolling(10, min_periods=1).std().fillna(0)
    df["vol_20d"] = pct_ret.rolling(20, min_periods=1).std().fillna(0)

    vol_ma20 = v.rolling(20, min_periods=1).mean().replace(0, 1.0)
    df["vol_ratio"] = (v / vol_ma20).clip(0, 10)

    prev5 = c.shift(5).fillna(c.iloc[0])
    prev20 = c.shift(20).fillna(c.iloc[0])
    df["roc_5"] = ((c - prev5) / prev5.replace(0, 1e-10)).clip(-0.5, 0.5)
    df["roc_20"] = ((c - prev20) / prev20.replace(0, 1e-10)).clip(-0.5, 0.5)

    return df.fillna(0).replace([np.inf, -np.inf], 0)


def _calc_metrics(pred, actual):
    rmse = float(np.sqrt(np.mean((actual - pred) ** 2)))
    mae = float(np.mean(np.abs(actual - pred)))
    mape = float(np.mean(np.abs((actual - pred) / np.maximum(actual, 1e-10))) * 100)
    return round(rmse, 4), round(mae, 4), round(mape, 2)


# ── Train a single model on one stock ────────────────────────────────────────
def _train_and_eval(close, volume, model_name):
    features = _build_features(close, volume)
    X = features.values[:-1]
    y = close[1:]
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    if model_name == "XGBoost":
        model = xgb.XGBRegressor(
            n_estimators=200, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0,
        )
        model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
        y_pred = model.predict(X_test)

    elif model_name == "MLP":
        scaler = MinMaxScaler()
        y_scaled = scaler.fit_transform(y_train.reshape(-1, 1)).ravel()
        model = MLPRegressor(
            hidden_layer_sizes=(128, 64, 32), activation="relu", solver="adam",
            max_iter=200, learning_rate_init=0.001, early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=15, random_state=42,
        )
        model.fit(X_train, y_scaled)
        y_pred = scaler.inverse_transform(model.predict(X_test).reshape(-1, 1)).ravel()

    elif model_name == "Linear Regression":
        model = LinearRegression()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    elif model_name == "Random Forest":
        model = RandomForestRegressor(
            n_estimators=100, max_depth=8, random_state=42, n_jobs=-1,
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
    else:
        return None

    rmse, mae, mape = _calc_metrics(y_pred, y_test)
    return {
        "rmse": rmse, "mae": mae, "mape": mape,
        "actual": y_test.tolist(), "predicted": y_pred.tolist(),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN RENDER FUNCTION — called from app.py
# ═══════════════════════════════════════════════════════════════════════════════
def render_eda_tab(tab):
    with tab:
        st.subheader("🔬 EDA & Dataset Analysis")
        st.markdown(
            "Download a **multi-stock dataset** (5 tickers × 2 years), "
            "perform exploratory data analysis, and compare **4 ML models**."
        )

        # ── Session state ─────────────────────────────────────────────────
        if "eda_done" not in st.session_state:
            st.session_state.eda_done = False
        if "eda_data" not in st.session_state:
            st.session_state.eda_data = None

        eda_btn = st.button(
            "🚀 Run Dataset Analysis", type="primary", use_container_width=True,
            help="Downloads dataset once (cached), then runs full EDA + model comparison",
        )

        if eda_btn:
            _run_full_analysis()

        if st.session_state.eda_done and st.session_state.eda_data is not None:
            _render_results()
        elif not eda_btn:
            _render_placeholder()


def _run_full_analysis():
    with st.status("Running full dataset analysis …", expanded=True) as status:
        try:
            # Step 1 — Load / download dataset
            if os.path.exists(_DATASET_PATH):
                status.write("📂 Dataset found locally — loading from cache …")
            else:
                status.write("📥 Downloading dataset (5 stocks × 2 years) — first time only …")
            df = _download_dataset()
            status.write(f"✅ Dataset loaded: **{len(df):,} rows**, {df['Ticker'].nunique()} stocks")

            # Step 2 — EDA computations
            status.write("📊 Computing EDA statistics …")
            eda = _compute_eda(df)

            # Step 3 — Model comparison
            status.write("🤖 Training 4 models on each stock (20 total) …")
            comparison = _run_comparison(df, status)

            st.session_state.eda_data = {
                "df": df, "eda": eda, "comparison": comparison,
            }
            st.session_state.eda_done = True
            status.update(label="✅ Analysis complete!", state="complete")

        except Exception as exc:
            status.update(label="❌ Analysis failed", state="error")
            st.error(f"Error: {exc}")


# ── EDA computations ──────────────────────────────────────────────────────────
def _compute_eda(df):
    eda = {}
    for t in _TICKERS:
        sub = df[df["Ticker"] == t].sort_values("Date").reset_index(drop=True)
        close = sub["Close"].values
        ret = pd.Series(close).pct_change().dropna()
        eda[t] = {
            "n_rows": len(sub),
            "date_range": f"{sub['Date'].min().strftime('%Y-%m-%d')} → {sub['Date'].max().strftime('%Y-%m-%d')}",
            "mean_price": round(float(close.mean()), 2),
            "std_price": round(float(close.std()), 2),
            "min_price": round(float(close.min()), 2),
            "max_price": round(float(close.max()), 2),
            "mean_return": round(float(ret.mean() * 100), 4),
            "std_return": round(float(ret.std() * 100), 4),
            "skewness": round(float(stats.skew(ret)), 4),
            "kurtosis": round(float(stats.kurtosis(ret)), 4),
            "total_return": round(float((close[-1] / close[0] - 1) * 100), 2),
        }
    return eda


def _run_comparison(df, status):
    models = ["XGBoost", "MLP", "Linear Regression", "Random Forest"]
    results = []
    for t in _TICKERS:
        sub = df[df["Ticker"] == t].sort_values("Date").reset_index(drop=True)
        close = sub["Close"].values.astype(float)
        volume = sub["Volume"].values.astype(float)
        for m in models:
            status.write(f"  ⏳ {m} on {t} …")
            r = _train_and_eval(close, volume, m)
            if r:
                results.append({"Ticker": t, "Model": m, **{k: v for k, v in r.items() if k not in ("actual", "predicted")}})
    return pd.DataFrame(results)


# ── Render results ────────────────────────────────────────────────────────────
def _render_results():
    data = st.session_state.eda_data
    df = data["df"]
    eda = data["eda"]
    comp = data["comparison"]

    # ── Section 1: Dataset Overview ───────────────────────────────────
    st.markdown("---")
    st.subheader("📁 Dataset Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Rows", f"{len(df):,}")
    c2.metric("Stocks", df["Ticker"].nunique())
    c3.metric("Date Range", f"{df['Date'].min().strftime('%Y-%m')} → {df['Date'].max().strftime('%Y-%m')}")
    c4.metric("Cached At", _DATASET_PATH.split("project")[-1])

    with st.expander("📋 Dataset Preview (first 20 rows)", expanded=False):
        st.dataframe(df.head(20), use_container_width=True, hide_index=True)

    with st.expander("📋 Dataset Info", expanded=False):
        info_df = pd.DataFrame({
            "Column": df.columns,
            "Dtype": [str(d) for d in df.dtypes],
            "Non-Null": [int(df[c].notna().sum()) for c in df.columns],
            "Null": [int(df[c].isna().sum()) for c in df.columns],
        })
        st.dataframe(info_df, use_container_width=True, hide_index=True)

    # ── Section 2: Statistical Summary ────────────────────────────────
    st.markdown("---")
    st.subheader("📐 Statistical Summary")
    stat_rows = []
    for t, s in eda.items():
        stat_rows.append({
            "Ticker": t,
            "Rows": s["n_rows"],
            "Date Range": s["date_range"],
            "Mean Price ($)": s["mean_price"],
            "Std Price ($)": s["std_price"],
            "Min ($)": s["min_price"],
            "Max ($)": s["max_price"],
            "Mean Daily Return (%)": s["mean_return"],
            "Return Volatility (%)": s["std_return"],
            "Skewness": s["skewness"],
            "Kurtosis": s["kurtosis"],
            "Total Return (%)": s["total_return"],
        })
    st.dataframe(pd.DataFrame(stat_rows), use_container_width=True, hide_index=True)

    # ── Section 3: EDA Charts ────────────────────────────────────────
    st.markdown("---")
    st.subheader("📈 Exploratory Data Analysis")

    # 3a — Normalized prices
    st.markdown("#### Price History (Normalized to Base 100)")
    fig_norm = go.Figure()
    colors = {"AAPL": "#1a73e8", "TSLA": "#ea4335", "JPM": "#34a853", "AMZN": "#ff9500", "NVDA": "#9c27b0"}
    for t in _TICKERS:
        sub = df[df["Ticker"] == t].sort_values("Date")
        norm = sub["Close"].values / sub["Close"].values[0] * 100
        fig_norm.add_trace(go.Scatter(
            x=sub["Date"], y=norm, name=t,
            line=dict(color=colors.get(t, "#888"), width=2),
        ))
    fig_norm.update_layout(
        template="plotly_dark", height=420,
        xaxis_title="Date", yaxis_title="Normalized Price (Base 100)",
        legend=dict(orientation="h", y=1.02),
        margin=dict(l=0, r=0, t=30, b=0),
    )
    st.plotly_chart(fig_norm, use_container_width=True)

    # 3b — Returns distribution
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("#### Daily Returns Distribution")
        fig_ret = go.Figure()
        for t in _TICKERS:
            sub = df[df["Ticker"] == t].sort_values("Date")
            ret = sub["Close"].pct_change().dropna() * 100
            fig_ret.add_trace(go.Histogram(
                x=ret, name=t, opacity=0.6, nbinsx=60,
                marker_color=colors.get(t, "#888"),
            ))
        fig_ret.update_layout(
            template="plotly_dark", height=380, barmode="overlay",
            xaxis_title="Daily Return (%)", yaxis_title="Frequency",
            legend=dict(orientation="h", y=1.02),
            margin=dict(l=0, r=0, t=30, b=0),
        )
        st.plotly_chart(fig_ret, use_container_width=True)

    # 3c — Correlation heatmap
    with col_r:
        st.markdown("#### Cross-Stock Return Correlation")
        ret_df = pd.DataFrame()
        for t in _TICKERS:
            sub = df[df["Ticker"] == t].sort_values("Date").reset_index(drop=True)
            ret_df[t] = sub["Close"].pct_change()
        corr = ret_df.corr()
        fig_corr = go.Figure(go.Heatmap(
            z=corr.values, x=corr.columns.tolist(), y=corr.index.tolist(),
            colorscale="RdBu_r", zmin=-1, zmax=1,
            text=np.round(corr.values, 2), texttemplate="%{text}",
        ))
        fig_corr.update_layout(
            template="plotly_dark", height=380,
            margin=dict(l=0, r=0, t=10, b=0),
        )
        st.plotly_chart(fig_corr, use_container_width=True)

    # 3d — Rolling volatility
    col_v1, col_v2 = st.columns(2)
    with col_v1:
        st.markdown("#### 20-Day Rolling Volatility")
        fig_vol = go.Figure()
        for t in _TICKERS:
            sub = df[df["Ticker"] == t].sort_values("Date")
            rv = sub["Close"].pct_change().rolling(20).std() * np.sqrt(252) * 100
            fig_vol.add_trace(go.Scatter(
                x=sub["Date"], y=rv, name=t,
                line=dict(color=colors.get(t, "#888"), width=1.5),
            ))
        fig_vol.update_layout(
            template="plotly_dark", height=350,
            xaxis_title="Date", yaxis_title="Annualized Vol (%)",
            legend=dict(orientation="h", y=1.02),
            margin=dict(l=0, r=0, t=30, b=0),
        )
        st.plotly_chart(fig_vol, use_container_width=True)

    # 3e — Average daily volume
    with col_v2:
        st.markdown("#### Average Daily Volume")
        avg_vols = []
        for t in _TICKERS:
            sub = df[df["Ticker"] == t]
            avg_vols.append({"Ticker": t, "Avg Volume (M)": round(sub["Volume"].mean() / 1e6, 2)})
        vol_df = pd.DataFrame(avg_vols)
        fig_bv = go.Figure(go.Bar(
            x=vol_df["Ticker"], y=vol_df["Avg Volume (M)"],
            marker_color=[colors.get(t, "#888") for t in vol_df["Ticker"]],
        ))
        fig_bv.update_layout(
            template="plotly_dark", height=350,
            xaxis_title="Stock", yaxis_title="Avg Volume (Millions)",
            margin=dict(l=0, r=0, t=10, b=0),
        )
        st.plotly_chart(fig_bv, use_container_width=True)

    # ── Section 4: Model Comparison ──────────────────────────────────
    st.markdown("---")
    st.subheader("🏆 4-Model Comparison Across 5 Stocks")

    # Winner summary
    avg_mape = comp.groupby("Model")["mape"].mean().sort_values()
    overall_winner = avg_mape.index[0]
    st.markdown(
        f'<div style="background:#0d2e1a;border-left:4px solid #34a853;'
        f'padding:14px 18px;border-radius:0 8px 8px 0;margin:10px 0;font-size:1.05em;">'
        f'✅ <b>Overall Winner: {overall_winner}</b> — lowest average MAPE '
        f'({avg_mape.iloc[0]:.2f}%) across all 5 stocks</div>',
        unsafe_allow_html=True,
    )

    # Full results table
    st.markdown("#### Detailed Results (per stock × per model)")
    display_comp = comp.copy()
    display_comp["RMSE ($)"] = display_comp["rmse"]
    display_comp["MAE ($)"] = display_comp["mae"]
    display_comp["MAPE (%)"] = display_comp["mape"]
    st.dataframe(
        display_comp[["Ticker", "Model", "RMSE ($)", "MAE ($)", "MAPE (%)"]],
        use_container_width=True, hide_index=True,
    )

    # Average MAPE bar chart
    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.markdown("#### Average MAPE by Model")
        model_colors = {
            "XGBoost": "#1a73e8", "MLP": "#ff9500",
            "Linear Regression": "#888888", "Random Forest": "#34a853",
        }
        fig_mape = go.Figure(go.Bar(
            x=avg_mape.index.tolist(),
            y=avg_mape.values.tolist(),
            marker_color=[model_colors.get(m, "#888") for m in avg_mape.index],
            text=[f"{v:.2f}%" for v in avg_mape.values],
            textposition="auto",
        ))
        fig_mape.update_layout(
            template="plotly_dark", height=380,
            xaxis_title="Model", yaxis_title="Average MAPE (%)",
            margin=dict(l=0, r=0, t=10, b=0),
        )
        st.plotly_chart(fig_mape, use_container_width=True)

    # MAPE per stock grouped bar
    with col_m2:
        st.markdown("#### MAPE by Stock & Model")
        fig_grp = go.Figure()
        for m in ["XGBoost", "MLP", "Linear Regression", "Random Forest"]:
            sub = comp[comp["Model"] == m]
            fig_grp.add_trace(go.Bar(
                x=sub["Ticker"], y=sub["mape"], name=m,
                marker_color=model_colors.get(m, "#888"),
            ))
        fig_grp.update_layout(
            template="plotly_dark", height=380, barmode="group",
            xaxis_title="Stock", yaxis_title="MAPE (%)",
            legend=dict(orientation="h", y=1.02),
            margin=dict(l=0, r=0, t=30, b=0),
        )
        st.plotly_chart(fig_grp, use_container_width=True)

    # Winner per stock
    st.markdown("#### 🏅 Winner Per Stock")
    winner_rows = []
    for t in _TICKERS:
        sub = comp[comp["Ticker"] == t]
        best = sub.loc[sub["mape"].idxmin()]
        winner_rows.append({
            "Ticker": t,
            "Best Model": best["Model"],
            "MAPE (%)": best["mape"],
            "RMSE ($)": best["rmse"],
            "MAE ($)": best["mae"],
        })
    st.dataframe(pd.DataFrame(winner_rows), use_container_width=True, hide_index=True)

    # Save results
    comp.to_csv(os.path.join("outputs", "eda_model_comparison.csv"), index=False)
    st.caption(f"Dataset cached at `data/market_dataset.csv` — results saved to `outputs/eda_model_comparison.csv`")


def _render_placeholder():
    st.info("👆 Click **Run Dataset Analysis** to download the dataset and run the full pipeline.")
    st.markdown("""
### What This Tab Does

1. **Downloads** a 5-stock dataset (AAPL, TSLA, JPM, AMZN, NVDA × 2 years) via Yahoo Finance
   - **First run:** downloads and saves to `data/market_dataset.csv`
   - **Subsequent runs:** loads instantly from the cached file
2. **Exploratory Data Analysis:**
   - Normalized price comparison, return distributions, correlation heatmap
   - Rolling volatility, volume analysis, statistical summary
3. **Trains 4 ML Models** on each stock using identical 21 features:

| Model | Type | Description |
|---|---|---|
| **XGBoost** | Gradient Boosting | 200 trees, depth 5, lr 0.05 |
| **MLP** | Neural Network | 128→64→32 neurons, ReLU, Adam |
| **Linear Regression** | Linear Baseline | Simple least-squares regression |
| **Random Forest** | Ensemble | 100 trees, max depth 8 |

4. **Compares** all models on RMSE, MAE, and MAPE across all 5 stocks
5. **Determines the overall winner** — expected: XGBoost (confirms thesis)
""")
