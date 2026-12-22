# ML-Driven Algorithmic Pairs Trading (NSE Equities)

A quantitative finance project that combines **Machine Learning (PCA + K-Means Clustering)** with **Statistical Cointegration** to automatically discover and backtest mean-reverting stock pairs on the National Stock Exchange (NSE).

> **Disclaimer:** For educational and research purposes only. Not financial advice.

## How It Works

1. **Data Collection:** Downloads daily adjusted close prices for liquid Nifty 50 stocks using `yfinance`.
2. **ML Pair Selection (Unsupervised Learning):**
   - Computes daily log returns and standardizes them.
   - Applies **Principal Component Analysis (PCA)** to extract latent return factors.
   - Uses **K-Means Clustering** to group stocks with similar risk/return behavior.
3. **Statistical Validation:** Tests every pair inside each cluster using the **Engle-Granger cointegration test** (`p < 0.05`) and calculates the **hedge ratio (beta)** via OLS regression.
4. **Trading Strategy & Backtest:**
   - Computes the rolling **z-score** of the price spread.
   - **Short Spread** (short A, long B) when `z > +2.0`; **Long Spread** (long A, short B) when `z < -2.0`; **Exit** when `|z| < 0.5`.
   - Deducts realistic **transaction costs / slippage** (default: 5 bps per leg) on every trade.
5. **Performance Metrics:** Annualized Return, Volatility, **Sharpe Ratio**, **Maximum Drawdown**, and Win Rate.

## Results

Run `python pairs_trading.py` to generate and populate the plots below:

<p align="center">
  <img src="results/spread_zscore.png" width="48%" alt="Spread Z-Score & Signals" />
  <img src="results/equity_curve.png" width="48%" alt="Strategy Equity Curve" />
</p>

## Repository Structure

```text
ml-pairs-trading/
├── results/
│   ├── spread_zscore.png      # Generated spread z-score & entry/exit signals
│   └── equity_curve.png       # Generated cumulative return & drawdown plot
├── pairs_trading.py           # End-to-end ML pair discovery & backtest script
├── requirements.txt           # Python dependencies
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt
python pairs_trading.py
```

You can easily customize the stock universe, date range, z-score thresholds, or transaction costs at the top of `pairs_trading.py`.
