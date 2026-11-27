# Project Changelog — Enhanced Evaluation Build

## Dashboard improvements
- Added selectable feature histogram and class-wise boxplot to Exploratory Analysis.
- Added predictor-to-target Pearson correlation chart.
- Added model cross-validation comparison chart.
- Added explicit holdout-versus-majority-baseline interpretation.
- Improved selected-model display so the full algorithm name is visible.

## Prediction Lab improvements
- Added four historical-quantile scenario presets.
- Added concise help text for each input field.
- Added low-separation output warnings.
- Clarified that probabilities are not independently calibrated and that no live feed is connected.

## Documentation improvements
- Rebuilt the evaluation report from the included `model_evaluation.json` and `model_metrics.csv`.
- Expanded README and START_HERE instructions.
- Added a feature guide and code-level viva questions.

## Validation performed during packaging
- `app.py` passed Python syntax compilation.
- `train_model.py` executed successfully against the packaged dataset.
- The regenerated holdout artifacts report 55.8% accuracy, 54.9% balanced accuracy, 0.617 F1 (UP), 0.594 ROC-AUC and confusion matrix [[101, 129], [92, 178]].


## Frontend visual refresh
- Added a consistent research-terminal masthead across pages.
- Refined sidebar identity and historical research status.
- Added responsive historical market snapshot cards to the overview.
- Refined hero styling, typography, hover states and small-screen layout.
- Made historical-data and no-live-feed status more prominent to avoid implying real-time market connectivity.


## Final evaluation visualizations and checks
- Added ROC and precision–recall curves computed from the saved chronological holdout predictions.
- Added a 50-observation rolling holdout-accuracy chart to expose time variation rather than reporting only one aggregate score.
- Restricted the correlation heatmap to predictor features; target and same-day Nifty outcome columns are excluded.
- Clarified the meaning of UP/DOWN in the Prediction Lab.
- Updated dependency minimums and Windows launch guidance.
- Re-ran `train_model.py` successfully; selected model and evaluation artifacts were regenerated from the packaged dataset.
- Verified Python syntax compilation for both Python source files. Full Streamlit browser rendering was not run in the packaging environment because Streamlit is not installed there.
