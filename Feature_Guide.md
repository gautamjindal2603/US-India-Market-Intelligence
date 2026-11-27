# Feature Guide — US–India Market Trends Predictor

The dashboard accepts 13 numeric predictor features from the supplied dataset. These descriptions explain the names and intended indicator families; consult the original dataset/provider documentation for exact source conventions and units.

| Feature | Plain-language meaning |
|---|---|
| `sp500_chg` | S&P 500 overnight/period change input |
| `nasdaq_chg` | Nasdaq change input |
| `dow_chg` | Dow Jones change input |
| `vix_chg` | Change in the VIX volatility indicator |
| `us10y_chg` | Change in the US 10-year Treasury yield input |
| `dxy_chg` | Change in the US Dollar Index input |
| `crude_chg` | Crude-oil change input |
| `gold_chg` | Gold-price change input |
| `usdinr_chg` | USD/INR exchange-rate change input |
| `nikkei_chg` | Nikkei index change input |
| `hangseng_chg` | Hang Seng index change input |
| `sp500_vol5` | Five-observation S&P 500 volatility feature already present in the dataset |
| `sp500_mom5` | Five-observation S&P 500 momentum feature already present in the dataset |

Target:
- `nifty_up = 1`: Nifty opening direction is UP.
- `nifty_up = 0`: Nifty opening direction is DOWN.

Leakage prevention:
- `nifty_gap` and `nifty_ret` are outcome-related columns and are not passed to the classifier as predictors.

Interpretation caution:
- Feature importance and Pearson correlation are descriptive diagnostics, not causal explanations.
- Verify the source dataset's unit conventions before manually entering real-world values.
