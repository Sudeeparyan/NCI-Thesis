"""
Generate all static figures for the thesis report.
Saves PNGs to project/figures/ — run once, use in report/PPT.
Usage: python generate_figures.py
"""
import os, warnings, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import xgboost as xgb
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", font_scale=1.1)

FIG_DIR = os.path.join(os.path.dirname(__file__), "figures")
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "market_dataset.csv")
TICKERS = ["AAPL", "TSLA", "JPM", "AMZN", "NVDA"]
COLORS = {"AAPL": "#1a73e8", "TSLA": "#ea4335", "JPM": "#34a853", "AMZN": "#ff9500", "NVDA": "#9c27b0"}
MODEL_COLORS = {"XGBoost": "#1a73e8", "MLP": "#ff9500", "Linear Regression": "#888888", "Random Forest": "#34a853"}

os.makedirs(FIG_DIR, exist_ok=True)

# ── Load dataset ──────────────────────────────────────────────────────────────
print("Loading dataset...")
df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
print(f"  {len(df)} rows, {df['Ticker'].nunique()} stocks")


# ── Feature builder (same 21 features as app.py) ─────────────────────────────
def build_features(close, volume=None):
    c = pd.Series(np.array(close, dtype=float))
    n = len(c)
    v = pd.Series(np.array(volume, dtype=float) if volume is not None else np.full(n, 1e6))
    feat = pd.DataFrame(index=c.index)
    for lag in [1, 2, 3, 5, 10, 20]:
        feat[f"ret_{lag}d"] = c.pct_change(lag).fillna(0).clip(-0.5, 0.5)
    ma5 = c.rolling(5, min_periods=1).mean()
    ma20 = c.rolling(20, min_periods=1).mean()
    ma50 = c.rolling(50, min_periods=1).mean()
    feat["price_ma5"] = (c / ma5).replace([np.inf, -np.inf], 1.0)
    feat["price_ma20"] = (c / ma20).replace([np.inf, -np.inf], 1.0)
    feat["price_ma50"] = (c / ma50).replace([np.inf, -np.inf], 1.0)
    feat["ma5_ma20"] = (ma5 / ma20).replace([np.inf, -np.inf], 1.0)
    feat["ma20_ma50"] = (ma20 / ma50).replace([np.inf, -np.inf], 1.0)
    delta = c.diff()
    gain = delta.where(delta > 0, 0.0).rolling(14, min_periods=1).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14, min_periods=1).mean()
    feat["rsi"] = (100.0 - 100.0 / (1.0 + gain / loss.replace(0, 1e-10))) / 100.0
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    sig = macd.ewm(span=9, adjust=False).mean()
    sc = c.replace(0, 1e-10)
    feat["macd_ratio"] = (macd / sc).clip(-0.2, 0.2)
    feat["macd_hist_ratio"] = ((macd - sig) / sc).clip(-0.1, 0.1)
    bb_mid = c.rolling(20, min_periods=1).mean()
    bb_std = c.rolling(20, min_periods=1).std(ddof=0).fillna(0)
    bb_range = ((bb_mid + 2 * bb_std) - (bb_mid - 2 * bb_std)).replace(0, 1.0)
    feat["bb_pos"] = ((c - (bb_mid - 2 * bb_std)) / bb_range).clip(0, 1)
    feat["bb_width"] = (bb_std / bb_mid.replace(0, 1e-10)).clip(0, 0.5)
    pct = c.pct_change().fillna(0)
    feat["vol_10d"] = pct.rolling(10, min_periods=1).std().fillna(0)
    feat["vol_20d"] = pct.rolling(20, min_periods=1).std().fillna(0)
    feat["vol_ratio"] = (v / v.rolling(20, min_periods=1).mean().replace(0, 1.0)).clip(0, 10)
    p5 = c.shift(5).fillna(c.iloc[0])
    p20 = c.shift(20).fillna(c.iloc[0])
    feat["roc_5"] = ((c - p5) / p5.replace(0, 1e-10)).clip(-0.5, 0.5)
    feat["roc_20"] = ((c - p20) / p20.replace(0, 1e-10)).clip(-0.5, 0.5)
    return feat.fillna(0).replace([np.inf, -np.inf], 0)


def calc_metrics(pred, actual):
    rmse = float(np.sqrt(np.mean((actual - pred) ** 2)))
    mae = float(np.mean(np.abs(actual - pred)))
    mape = float(np.mean(np.abs((actual - pred) / np.maximum(actual, 1e-10))) * 100)
    return round(rmse, 4), round(mae, 4), round(mape, 2)


def train_eval(close, volume, model_name):
    features = build_features(close, volume)
    X = features.values[:-1]; y = close[1:]
    s = int(len(X) * 0.8)
    Xtr, Xte, ytr, yte = X[:s], X[s:], y[:s], y[s:]
    if model_name == "XGBoost":
        m = xgb.XGBRegressor(n_estimators=200, max_depth=5, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0)
        m.fit(Xtr, ytr, eval_set=[(Xte, yte)], verbose=False)
        yp = m.predict(Xte)
        fi = dict(zip(features.columns, m.feature_importances_))
    elif model_name == "MLP":
        sc = MinMaxScaler(); ys = sc.fit_transform(ytr.reshape(-1,1)).ravel()
        m = MLPRegressor(hidden_layer_sizes=(128,64,32), max_iter=200, early_stopping=True,
                         validation_fraction=0.1, n_iter_no_change=15, random_state=42)
        m.fit(Xtr, ys)
        yp = sc.inverse_transform(m.predict(Xte).reshape(-1,1)).ravel()
        fi = None
    elif model_name == "Linear Regression":
        m = LinearRegression(); m.fit(Xtr, ytr); yp = m.predict(Xte); fi = None
    elif model_name == "Random Forest":
        m = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1)
        m.fit(Xtr, ytr); yp = m.predict(Xte)
        fi = dict(zip(features.columns, m.feature_importances_))
    else:
        return None
    rmse, mae, mape = calc_metrics(yp, yte)
    return {"rmse": rmse, "mae": mae, "mape": mape, "actual": yte, "predicted": yp, "fi": fi}


def savefig(name):
    path = os.path.join(FIG_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  [OK] Saved {name}")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 1: Normalized Price Trends
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[1/12] Normalized Price Trends...")
fig, ax = plt.subplots(figsize=(14, 6))
for t in TICKERS:
    sub = df[df["Ticker"] == t].sort_values("Date")
    norm = sub["Close"].values / sub["Close"].values[0] * 100
    ax.plot(sub["Date"], norm, label=t, color=COLORS[t], linewidth=1.5)
ax.set_title("Normalized Price Trends (Base=100)", fontsize=14, fontweight="bold")
ax.set_xlabel("Date"); ax.set_ylabel("Price (Base 100)")
ax.legend(); ax.grid(True, alpha=0.3)
savefig("eda_price_trends.png")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 2: Daily Returns Distribution
# ═══════════════════════════════════════════════════════════════════════════════
print("[2/12] Daily Returns Distribution...")
fig, axes = plt.subplots(1, 5, figsize=(20, 4), sharey=True)
for i, t in enumerate(TICKERS):
    sub = df[df["Ticker"] == t].sort_values("Date")
    ret = sub["Close"].pct_change().dropna() * 100
    axes[i].hist(ret, bins=50, color=COLORS[t], alpha=0.7, edgecolor="white")
    axes[i].set_title(t, fontweight="bold")
    axes[i].set_xlabel("Daily Return (%)")
    axes[i].axvline(0, color="black", linestyle="--", alpha=0.5)
    axes[i].text(0.95, 0.95, f"μ={ret.mean():.3f}%\nσ={ret.std():.3f}%",
                 transform=axes[i].transAxes, ha="right", va="top", fontsize=8,
                 bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))
axes[0].set_ylabel("Frequency")
fig.suptitle("Daily Returns Distribution", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
savefig("eda_returns_dist.png")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 3: Correlation Heatmaps (Price + Returns)
# ═══════════════════════════════════════════════════════════════════════════════
print("[3/12] Correlation Heatmaps...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
price_df = pd.DataFrame(); ret_df = pd.DataFrame()
for t in TICKERS:
    sub = df[df["Ticker"] == t].sort_values("Date").reset_index(drop=True)
    price_df[t] = sub["Close"]
    ret_df[t] = sub["Close"].pct_change()
sns.heatmap(price_df.corr(), annot=True, fmt=".3f", cmap="RdYlGn", ax=ax1, vmin=0.5, vmax=1)
ax1.set_title("Price Correlation", fontweight="bold")
sns.heatmap(ret_df.corr(), annot=True, fmt=".3f", cmap="RdYlGn", ax=ax2, vmin=0, vmax=1)
ax2.set_title("Returns Correlation", fontweight="bold")
plt.tight_layout()
savefig("eda_correlation.png")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 4: Rolling Volatility
# ═══════════════════════════════════════════════════════════════════════════════
print("[4/12] Rolling Volatility...")
fig, ax = plt.subplots(figsize=(14, 5))
for t in TICKERS:
    sub = df[df["Ticker"] == t].sort_values("Date")
    rv = sub["Close"].pct_change().rolling(20).std() * np.sqrt(252) * 100
    ax.plot(sub["Date"], rv, label=t, color=COLORS[t], linewidth=1.2)
ax.set_title("20-Day Rolling Annualized Volatility", fontsize=14, fontweight="bold")
ax.set_xlabel("Date"); ax.set_ylabel("Volatility (%)")
ax.legend(); ax.grid(True, alpha=0.3)
savefig("eda_volatility.png")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 5: Boxplot of Daily Returns
# ═══════════════════════════════════════════════════════════════════════════════
print("[5/12] Returns Boxplot...")
fig, ax = plt.subplots(figsize=(10, 5))
box_data = []
for t in TICKERS:
    sub = df[df["Ticker"] == t].sort_values("Date")
    ret = sub["Close"].pct_change().dropna() * 100
    box_data.append(ret.values)
bp = ax.boxplot(box_data, labels=TICKERS, patch_artist=True, showmeans=True,
                meanprops=dict(marker="^", markerfacecolor="green", markersize=8))
for patch, t in zip(bp["boxes"], TICKERS):
    patch.set_facecolor(COLORS[t]); patch.set_alpha(0.4)
ax.set_title("Daily Returns Distribution by Stock", fontsize=14, fontweight="bold")
ax.set_ylabel("Daily Return (%)")
ax.axhline(0, color="black", linestyle="--", alpha=0.3)
savefig("eda_boxplot.png")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 6: Average Volume
# ═══════════════════════════════════════════════════════════════════════════════
print("[6/12] Average Volume...")
fig, ax = plt.subplots(figsize=(10, 5))
vols = [(t, df[df["Ticker"] == t]["Volume"].mean() / 1e6) for t in TICKERS]
bars = ax.bar([v[0] for v in vols], [v[1] for v in vols],
              color=[COLORS[v[0]] for v in vols], alpha=0.8, edgecolor="white")
for bar, v in zip(bars, vols):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f"{v[1]:.1f}M", ha="center", fontweight="bold")
ax.set_title("Average Daily Trading Volume", fontsize=14, fontweight="bold")
ax.set_ylabel("Volume (Millions)")
savefig("eda_volume.png")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 7: Candlestick (AAPL last 60 days)
# ═══════════════════════════════════════════════════════════════════════════════
print("[7/12] Candlestick Chart (AAPL)...")
aapl = df[df["Ticker"] == "AAPL"].sort_values("Date").tail(60)
fig, ax = plt.subplots(figsize=(14, 5))
for _, row in aapl.iterrows():
    color = "#34a853" if row["Close"] >= row["Open"] else "#ea4335"
    ax.plot([row["Date"], row["Date"]], [row["Low"], row["High"]], color=color, linewidth=0.8)
    ax.plot([row["Date"], row["Date"]], [row["Open"], row["Close"]], color=color, linewidth=3)
ax.set_title("AAPL — Last 60 Trading Days (Candlestick)", fontsize=14, fontweight="bold")
ax.set_xlabel("Date"); ax.set_ylabel("Price ($)")
ax.grid(True, alpha=0.3)
savefig("eda_candlestick_aapl.png")

# ═══════════════════════════════════════════════════════════════════════════════
# TRAIN ALL MODELS
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[Training] 4 models × 5 stocks...")
MODELS = ["XGBoost", "MLP", "Linear Regression", "Random Forest"]
all_results = {}
comp_rows = []
for t in TICKERS:
    sub = df[df["Ticker"] == t].sort_values("Date").reset_index(drop=True)
    close = sub["Close"].values.astype(float)
    volume = sub["Volume"].values.astype(float)
    all_results[t] = {}
    for m in MODELS:
        print(f"  {m} on {t}...")
        r = train_eval(close, volume, m)
        all_results[t][m] = r
        comp_rows.append({"Ticker": t, "Model": m, "RMSE": r["rmse"], "MAE": r["mae"], "MAPE": r["mape"]})

comp_df = pd.DataFrame(comp_rows)
comp_df.to_csv(os.path.join(FIG_DIR, "..", "outputs", "eda_model_comparison.csv"), index=False)

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 8: Model Comparison Bar Chart
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[8/12] Model Comparison (Average MAPE)...")
avg = comp_df.groupby("Model")["MAPE"].mean().sort_values()
fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(avg.index, avg.values, color=[MODEL_COLORS.get(m, "#888") for m in avg.index],
              alpha=0.85, edgecolor="white")
for bar, v in zip(bars, avg.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
            f"{v:.2f}%", ha="center", fontweight="bold")
ax.set_title("Model Comparison — Average MAPE Across 5 Stocks", fontsize=14, fontweight="bold")
ax.set_ylabel("Average MAPE (%)")
savefig("model_comparison.png")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 9: MAPE by Stock & Model (grouped bar)
# ═══════════════════════════════════════════════════════════════════════════════
print("[9/12] MAPE by Stock & Model...")
fig, ax = plt.subplots(figsize=(14, 6))
x = np.arange(len(TICKERS)); w = 0.2
for i, m in enumerate(MODELS):
    vals = [comp_df[(comp_df["Ticker"] == t) & (comp_df["Model"] == m)]["MAPE"].values[0] for t in TICKERS]
    bars = ax.bar(x + i * w, vals, w, label=m, color=MODEL_COLORS.get(m, "#888"), alpha=0.85)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                f"{v:.1f}", ha="center", fontsize=7)
ax.set_xticks(x + 1.5 * w); ax.set_xticklabels(TICKERS)
ax.set_title("MAPE by Stock & Model", fontsize=14, fontweight="bold")
ax.set_ylabel("MAPE (%)"); ax.legend()
savefig("model_comparison_by_stock.png")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 10: Actual vs Predicted (XGBoost, best stock)
# ═══════════════════════════════════════════════════════════════════════════════
print("[10/12] Actual vs Predicted (XGBoost)...")
fig, axes = plt.subplots(1, 5, figsize=(22, 4), sharey=False)
for i, t in enumerate(TICKERS):
    r = all_results[t]["XGBoost"]
    axes[i].plot(r["actual"], label="Actual", color="black", linewidth=1.5)
    axes[i].plot(r["predicted"], label="XGBoost", color="#1a73e8", linewidth=1.2, linestyle="--")
    axes[i].set_title(f"{t} (MAPE={r['mape']}%)", fontweight="bold", fontsize=10)
    axes[i].legend(fontsize=7)
    axes[i].set_xlabel("Test Day")
axes[0].set_ylabel("Price ($)")
fig.suptitle("XGBoost — Actual vs Predicted (Test Set)", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
savefig("xgboost_predictions.png")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 11: XGBoost Feature Importance
# ═══════════════════════════════════════════════════════════════════════════════
print("[11/12] Feature Importance (XGBoost on AAPL)...")
fi = all_results["AAPL"]["XGBoost"]["fi"]
fi_sorted = dict(sorted(fi.items(), key=lambda x: x[1], reverse=True)[:15])
fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(list(fi_sorted.keys())[::-1], list(fi_sorted.values())[::-1], color="#1a73e8", alpha=0.8)
ax.set_title("Top 15 Features — XGBoost (AAPL)", fontsize=14, fontweight="bold")
ax.set_xlabel("Feature Importance")
savefig("xgboost_features.png")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 12: Prediction Error Distribution
# ═══════════════════════════════════════════════════════════════════════════════
print("[12/12] Prediction Error Distribution...")
fig, axes = plt.subplots(1, 4, figsize=(18, 4), sharey=True)
for i, m in enumerate(MODELS):
    errors = []
    for t in TICKERS:
        r = all_results[t][m]
        errors.extend((r["actual"] - r["predicted"]).tolist())
    axes[i].hist(errors, bins=40, color=MODEL_COLORS.get(m, "#888"), alpha=0.7, edgecolor="white")
    axes[i].set_title(m, fontweight="bold")
    axes[i].set_xlabel("Error ($)")
    axes[i].axvline(0, color="black", linestyle="--", alpha=0.5)
    axes[i].text(0.95, 0.95, f"μ={np.mean(errors):.2f}\nσ={np.std(errors):.2f}",
                 transform=axes[i].transAxes, ha="right", va="top", fontsize=8,
                 bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))
axes[0].set_ylabel("Frequency")
fig.suptitle("Prediction Error Distribution (All Stocks)", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
savefig("prediction_error_dist.png")

# ═══════════════════════════════════════════════════════════════════════════════
# SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print(f"All figures saved to: {FIG_DIR}")
print(f"{'='*60}")
print(f"\nOverall Winner: {avg.index[0]} (avg MAPE = {avg.iloc[0]:.2f}%)")
print("\nWinner per stock:")
for t in TICKERS:
    best_m = min(MODELS, key=lambda m: all_results[t][m]["mape"])
    print(f"  {t}: {best_m} (MAPE={all_results[t][best_m]['mape']}%)")
print(f"\nFiles generated: {len(os.listdir(FIG_DIR))} figures")
