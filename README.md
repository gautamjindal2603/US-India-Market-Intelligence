# US–India Market Trends Predictor — Enhanced Evaluation Build

## Project objective
Estimate the next Nifty 50 opening direction (UP/DOWN) from overnight US and global market indicators. This is a supervised **binary classification** research prototype, not a trading system.

## Dataset
- 2,498 observations, 18 columns, dated 12 January 2015–30 December 2025.
- 13 predictor features: `sp500_chg`, `nasdaq_chg`, `dow_chg`, `vix_chg`, `us10y_chg`, `dxy_chg`, `crude_chg`, `gold_chg`, `usdinr_chg`, `nikkei_chg`, `hangseng_chg`, `sp500_vol5`, `sp500_mom5`.
- Target: `nifty_up` (1 = UP, 0 = DOWN).
- `nifty_gap` and `nifty_ret` are excluded from predictors to avoid target leakage.

## Models and evaluation
- Logistic Regression, Decision Tree, Random Forest and Gradient Boosting.
- Chronological 80/20 split; latest 20% reserved for final holdout.
- 5-fold expanding-window `TimeSeriesSplit` on the earlier 80%.
- Selection criterion: mean CV balanced accuracy, then mean CV F1 as tie-breaker.
- Holdout baselines: majority-class and S&P 500 sign heuristic.
- Metrics: accuracy, balanced accuracy, precision, recall, F1, ROC-AUC and confusion matrix.

The packaged training script was rerun while preparing this enhanced build. Its generated holdout result is **55.8% accuracy**, **54.9% balanced accuracy**, **0.617 F1 (UP)** and **0.594 ROC-AUC**, compared with **54.0% majority-baseline accuracy**. This is a modest historical result, not evidence of a dependable trading edge. Your local results can differ slightly if your Python/scikit-learn versions or dataset file differ; always run training before opening the dashboard so the displayed model and report artifacts are consistent.

## Enhancements in this build
- Clearer EDA with selectable feature distributions, class-wise boxplots and feature-to-target correlations.
- Cross-validation model comparison chart and baseline lift explanation.
- Holdout ROC and precision–recall curves, plus a 50-observation rolling-accuracy view.
- Predictor-only correlation heatmap so target/outcome columns are not mixed into the input-feature matrix.
- Prediction Lab presets: historical median, positive global risk sentiment, negative global risk sentiment and elevated volatility.
- Help text for the 13 input indicators.
- Prediction interpretation that flags low-separation outputs and explains that probabilities are not independently calibrated.
- Expanded methodology, limitations and synchronized evaluation report.

## Run on Windows / VS Code

Recommended: Python 3.11 or 3.12. Use the Python launcher (`py`) in PowerShell if `python` is not on PATH.
Open the **inner** `US_India_Market_Predictor` folder (the folder containing `app.py`) in VS Code.

```powershell
py -m pip install -r requirements.txt
py train_model.py
py -m streamlit run app.py
```

Open the localhost URL printed by Streamlit, usually `http://localhost:8501`.

If Streamlit is already running, stop it with `Ctrl+C` before retraining. After training, restart Streamlit so it reloads the new model and metrics.

## Generated files
- `models/best_model.pkl` — selected fitted model and feature list.
- `models/model_metrics.csv` — cross-validation comparison.
- `models/model_evaluation.json` — final holdout metrics.
- `models/holdout_predictions.csv` — date-wise holdout predictions.

## Important limitations
- No live market feed is connected.
- The supplied features are historical indicators; future relationships may change.
- Model probabilities have not been independently calibrated.
- Correlation and feature importance do not prove causality.
- No transaction costs, slippage, position sizing or executable trading strategy is modelled.
- The app is for academic learning only and is not financial advice.


## Frontend design
The dashboard uses a professional dark research-terminal visual system with a responsive layout, market-data snapshot cards based on the latest historical row, consistent navy/teal styling, and clear historical-data/no-live-feed labels. The visual snapshot is explicitly historical and must not be mistaken for current market prices.
