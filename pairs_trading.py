"""
ML-Driven Algorithmic Pairs Trading (NSE Equities)
Uses PCA + K-Means Clustering to group stocks, Engle-Granger cointegration
to select the best pair, and backtests a z-score mean-reversion strategy
including realistic transaction costs.
"""

import os
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint

warnings.filterwarnings("ignore")

# ======================== CONFIGURATION ========================
TICKERS = [
    "HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS", "KOTAKBANK.NS", "AXISBANK.NS",
    "TCS.NS", "INFY.NS", "WIPRO.NS", "HCLTECH.NS", "TECHM.NS",
    "RELIANCE.NS", "ONGC.NS", "BPCL.NS", "IOC.NS",
    "HINDUNILVR.NS", "ITC.NS", "NESTLEIND.NS", "BRITANNIA.NS",
    "MARUTI.NS", "TATAMOTORS.NS", "M&M.NS", "BAJAJ-AUTO.NS",
    "SUNPHARMA.NS", "DRREDDY.NS", "CIPLA.NS",
]

START_DATE = "2022-01-01"
END_DATE = "2025-12-31"
N_CLUSTERS = 5
PCA_COMPONENTS = 4
ENTRY_Z = 2.0
EXIT_Z = 0.5
LOOKBACK = 30
COST_BPS = 5  # Transaction cost + slippage per trade leg (basis points)
RESULTS_DIR = "results"
# ===============================================================


def download_data(tickers, start, end):
    print(f"Downloading data for {len(tickers)} stocks ({start} to {end})...")
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    prices = prices.dropna(axis=1, how="any")
    print(f"Loaded {prices.shape[1]} complete series with {prices.shape[0]} trading days.")
    return prices


def find_best_cointegrated_pair(prices, n_clusters=5, n_pca=4):
    # Daily log returns for clustering
    log_returns = np.log(prices / prices.shift(1)).dropna()
    X = StandardScaler().fit_transform(log_returns.T)

    # PCA + K-Means
    pca_features = PCA(n_components=min(n_pca, X.shape[1])).fit_transform(X)
    labels = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit_predict(pca_features)
    clusters = pd.Series(labels, index=prices.columns)

    best_pair = None
    best_pval = 1.0
    print("
Testing intra-cluster pairs for cointegration...")

    for cluster_id in range(n_clusters):
        members = clusters[clusters == cluster_id].index.tolist()
        if len(members) < 2:
            continue
        for s1, s2 in combinations(members, 2):
            score, pval, _ = coint(prices[s1], prices[s2])
            if pval < best_pval:
                best_pval = pval
                best_pair = (s1, s2)

    if best_pair is None:
        raise ValueError("No valid pairs found.")

    print(f"Best pair: {best_pair[0]} & {best_pair[1]} (Engle-Granger p-value = {best_pval:.4f})")
    return best_pair, best_pval


def backtest_pair(prices, s1, s2, lookback=30, entry_z=2.0, exit_z=0.5, cost_bps=5):
    df = pd.DataFrame({"s1": prices[s1], "s2": prices[s2]}).dropna()

    # Estimate hedge ratio (beta) via OLS
    X = sm.add_constant(df["s2"])
    model = sm.OLS(df["s1"], X).fit()
    hedge_ratio = model.params["s2"]

    df["spread"] = df["s1"] - hedge_ratio * df["s2"]
    df["mean"] = df["spread"].rolling(lookback).mean()
    df["std"] = df["spread"].rolling(lookback).std()
    df["zscore"] = (df["spread"] - df["mean"]) / df["std"]

    # Generate positions: +1 long spread (long s1, short s2), -1 short spread
    position = 0
    positions = []
    for z in df["zscore"]:
        if np.isnan(z):
            positions.append(0)
            continue
        if position == 0:
            if z > entry_z:
                position = -1
            elif z < -entry_z:
                position = 1
        elif position == 1 and z >= -exit_z:
            position = 0
        elif position == -1 and z <= exit_z:
            position = 0
        positions.append(position)

    df["position"] = positions
    df["prev_pos"] = df["position"].shift(1).fillna(0)

    # Returns of the two legs
    df["ret_s1"] = df["s1"].pct_change().fillna(0)
    df["ret_s2"] = df["s2"].pct_change().fillna(0)

    # Normalize leg weights so total notional = 1
    w1 = 1.0 / (1.0 + abs(hedge_ratio))
    w2 = abs(hedge_ratio) / (1.0 + abs(hedge_ratio))
    spread_ret = w1 * df["ret_s1"] - np.sign(hedge_ratio) * w2 * df["ret_s2"]

    # Apply transaction costs on position changes
    turnover = (df["position"] - df["prev_pos"]).abs()
    cost = turnover * (cost_bps / 10000.0)
    df["strat_ret"] = df["prev_pos"] * spread_ret - cost

    df["cum_ret"] = (1 + df["strat_ret"]).cumprod()
    df["running_max"] = df["cum_ret"].cummax()
    df["drawdown"] = df["cum_ret"] / df["running_max"] - 1

    # Performance metrics
    ann_factor = 252
    total_ret = df["cum_ret"].iloc[-1] - 1
    ann_ret = (1 + total_ret) ** (ann_factor / len(df)) - 1
    ann_vol = df["strat_ret"].std() * np.sqrt(ann_factor)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    max_dd = df["drawdown"].min()
    n_trades = int((turnover > 0).sum() // 2)

    metrics = {
        "Hedge Ratio (Beta)": hedge_ratio,
        "Total Return": total_ret,
        "Annualized Return": ann_ret,
        "Annualized Volatility": ann_vol,
        "Sharpe Ratio": sharpe,
        "Max Drawdown": max_dd,
        "Completed Round-Trips": n_trades,
    }
    return df, metrics


def save_plots(df, s1, s2, results_dir="results"):
    os.makedirs(results_dir, exist_ok=True)

    # Plot 1: Spread Z-Score with Entry/Exit levels
    plt.figure(figsize=(11, 5))
    plt.plot(df.index, df["zscore"], label="Spread Z-Score", color="#1A73E8", linewidth=1.2)
    plt.axhline(ENTRY_Z, color="#D93025", linestyle="--", label=f"Short Entry (+{ENTRY_Z})")
    plt.axhline(-ENTRY_Z, color="#1E8E3E", linestyle="--", label=f"Long Entry (-{ENTRY_Z})")
    plt.axhline(EXIT_Z, color="gray", linestyle=":", alpha=0.8)
    plt.axhline(-EXIT_Z, color="gray", linestyle=":", alpha=0.8)
    plt.axhline(0, color="black", linewidth=0.8, alpha=0.6)
    plt.title(f"Spread Z-Score: {s1} vs {s2}")
    plt.xlabel("Date")
    plt.ylabel("Z-Score")
    plt.legend(loc="upper right")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "spread_zscore.png"), dpi=150)
    plt.close()

    # Plot 2: Equity Curve & Drawdown
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    ax1.plot(df.index, (df["cum_ret"] - 1) * 100, color="#1E8E3E", linewidth=1.5, label="Pairs Strategy (%)")
    ax1.set_title(f"Cumulative Strategy Return & Drawdown ({s1} / {s2})")
    ax1.set_ylabel("Cumulative Return (%)")
    ax1.legend(loc="upper left")
    ax1.grid(alpha=0.25)

    ax2.fill_between(df.index, df["drawdown"] * 100, 0, color="#D93025", alpha=0.35, label="Drawdown (%)")
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Date")
    ax2.legend(loc="lower left")
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "equity_curve.png"), dpi=150)
    plt.close()
    print(f"Saved plots to '{results_dir}/spread_zscore.png' and '{results_dir}/equity_curve.png'.")


def main():
    prices = download_data(TICKERS, START_DATE, END_DATE)
    (s1, s2), pval = find_best_cointegrated_pair(prices, N_CLUSTERS, PCA_COMPONENTS)
    df, metrics = backtest_pair(prices, s1, s2, LOOKBACK, ENTRY_Z, EXIT_Z, COST_BPS)

    print("
=== Backtest Performance ===")
    print(f"Hedge Ratio (Beta)   : {metrics['Hedge Ratio (Beta)']:.4f}")
    print(f"Total Return         : {metrics['Total Return']*100:.2f}%")
    print(f"Annualized Return    : {metrics['Annualized Return']*100:.2f}%")
    print(f"Annualized Volatility: {metrics['Annualized Volatility']*100:.2f}%")
    print(f"Sharpe Ratio         : {metrics['Sharpe Ratio']:.2f}")
    print(f"Max Drawdown         : {metrics['Max Drawdown']*100:.2f}%")
    print(f"Completed Round-Trips: {metrics['Completed Round-Trips']}")

    save_plots(df, s1, s2, RESULTS_DIR)


if __name__ == "__main__":
    main()
