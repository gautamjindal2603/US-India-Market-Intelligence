# US–India Market Trends Predictor
## Machine Learning Project — Evaluation Report

### 1. Problem Statement
This project studies whether overnight US and global market indicators contain information useful for estimating the next Indian trading session's Nifty 50 opening direction.

### 2. Objective
Build and compare supervised classification models that predict `nifty_up`:
- `1` = Nifty opening UP
- `0` = Nifty opening DOWN

### 3. Dataset
The supplied dataset contains **2,498 observations and 18 columns**, covering **12 January 2015 to 30 December 2025**. The inspected dataset contains **0 missing cells and 0 duplicate rows**. The 13 predictors are S&P 500, Nasdaq, Dow Jones, VIX, US 10-year yield, DXY, crude oil, gold, USD/INR, Nikkei, Hang Seng, five-observation S&P volatility and five-observation S&P momentum. The columns `nifty_gap` and `nifty_ret` are excluded from model inputs because they describe the Indian market outcome and could cause target leakage.

### 4. Preprocessing
- Parse and sort `india_date` chronologically.
- Convert predictor columns to numeric values.
- Median imputation is placed inside each model pipeline.
- Standardization is applied to Logistic Regression.
- No random shuffling is used.
- The supplied dataset has no missing cells; the imputation step is retained as a pipeline safeguard.

### 5. Models
Four supervised classification algorithms are compared:
1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Gradient Boosting

### 6. Evaluation Method
The earliest 80% (1,998 observations) is used for model development. Expanding-window 5-fold `TimeSeriesSplit` cross-validation selects the model using mean balanced accuracy, with F1 as a tie-breaker. The latest 20% (500 observations) is held out for one final evaluation after model selection. A majority-class baseline and S&P 500 sign heuristic are included for context.

### 7. Results

**Cross-validation model selection (development period only):**

| Model | Mean CV balanced accuracy | Mean CV F1 | Mean CV ROC-AUC |
|---|---:|---:|---:|
| Random Forest | 0.612 | 0.640 | 0.644 |
| Gradient Boosting | 0.607 | 0.652 | 0.636 |\n| Logistic Regression | 0.585 | 0.620 | 0.631 |\n| Decision Tree | 0.559 | 0.586 | 0.595 |

**Final chronological holdout (500 observations):**
- Selected model: **Random Forest**
- Holdout period: **2023-10-12 to 2025-12-30**
- Accuracy: **55.8%**
- Balanced accuracy: **54.9%**
- Precision (UP): **58.0%**
- Recall (UP): **65.9%**
- F1 (UP): **0.617**
- ROC-AUC: **0.594**
- Majority-class baseline accuracy: **54.0%**
- S&P 500 sign heuristic accuracy: **55.2%**
- Confusion matrix `[[TN, FP], [FN, TP]]`: `[[101, 129], [92, 178]]`

The holdout accuracy is only **1.8 percentage points** above the majority-class baseline. This is a modest result and is not evidence of a reliable trading signal.

### 8. Discussion
Random Forest ranked first on development-period cross-validation balanced accuracy. On the final holdout it achieved 55.8% accuracy versus 54.0% for the majority-class baseline. Its balanced accuracy was 54.9%, indicating that class-wise performance is limited. The model identified 178 of 270 actual UP cases and 101 of 230 actual DOWN cases. It also made 129 false UP predictions and 92 false DOWN predictions.

### 9. Limitations
- The dashboard uses the supplied historical CSV; no live market feed is connected.
- Market behaviour changes over time, so historical relationships may not persist.
- The final holdout covers one historical period; performance should be checked across additional rolling periods.
- Model probabilities have not been independently calibrated.
- Feature importance and correlation describe associations; they do not establish causality.
- No transaction costs, slippage or executable trading strategy are modelled.
- The project is for academic learning and is not financial advice.

### 10. Dashboard Evaluation Visualizations
The Model Evaluation page includes the ROC curve and precision–recall curve computed from the saved final-holdout probabilities. It also includes a 50-observation rolling-accuracy chart to show how correctness varies through the holdout period. These charts are descriptive; they do not calibrate probabilities or establish trading profitability. The Exploratory Analysis correlation heatmap uses predictor columns only and excludes the target and same-day Nifty outcome columns.

### 11. Conclusion
The project demonstrates a time-series classification workflow including chronological data handling, leakage-aware feature selection, expanding-window cross-validation, model comparison, final holdout evaluation, exploratory visualization and an interactive prediction interface. The tested model provides only a small improvement over a majority-class baseline, so further research and validation are needed before claiming practical predictive value.
