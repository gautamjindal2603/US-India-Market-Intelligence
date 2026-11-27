# Viva Preparation — US–India Market Trends Predictor

1. **What is the objective?**  
   To classify the next Nifty 50 opening direction (UP/DOWN) using overnight US and global market indicators.

2. **Why is this a classification problem?**  
   The target `nifty_up` has two classes: 1 (UP) and 0 (DOWN).

3. **What is the target variable?**  
   `nifty_up`.

4. **Why are `nifty_gap` and `nifty_ret` excluded from input features?**  
   They describe the Indian market outcome. Including them could leak information about the target and make evaluation misleading.

5. **Why do we sort by date?**  
   To preserve the real chronological order in which predictions would be made.

6. **Why not use a random train-test split?**  
   Random splitting can let later observations influence training while earlier observations are tested, which is inappropriate for forecasting.

7. **What is TimeSeriesSplit?**  
   An expanding-window cross-validation method: each successive fold trains on earlier observations and validates on a later block.

8. **What is the final holdout set?**  
   The latest 20% of observations, kept separate from model selection for final evaluation.

9. **What is Logistic Regression?**  
   A linear classification algorithm that estimates class probabilities using the logistic function.

10. **What is a Decision Tree?**  
    A model that learns feature-based decision rules by recursively splitting the data.

11. **What is Random Forest?**  
    An ensemble of decision trees trained with randomness; their outputs are combined to improve robustness.

12. **What is Gradient Boosting?**  
    An ensemble that builds models sequentially, with each new model attempting to correct previous errors.

13. **Why use StandardScaler for Logistic Regression?**  
    Scaling puts features on comparable numerical ranges and can help optimization.

14. **What is median imputation?**  
    Replacing missing numeric values with the median calculated from training data within the pipeline.

15. **What is accuracy?**  
    The proportion of all predictions that are correct.

16. **What is precision for UP?**  
    Of all observations predicted UP, the proportion that were actually UP.

17. **What is recall for UP?**  
    Of all actual UP observations, the proportion correctly identified as UP.

18. **What is F1-score?**  
    The harmonic mean of precision and recall.

19. **What is balanced accuracy?**  
    The average recall across the two classes; useful when class frequencies differ.

20. **What is ROC-AUC?**  
    A measure of how well predicted scores rank positive cases above negative cases across thresholds.

21. **What does the confusion matrix show?**  
    True negatives, false positives, false negatives and true positives.

22. **Why compare with a majority-class baseline?**  
    To check whether the ML model improves on simply predicting the most frequent class.

23. **Does correlation prove causation?**  
    No. Correlation measures association, not causal influence.

24. **Is the dashboard connected to live market data?**  
    No. The current version uses the supplied historical CSV and user-entered hypothetical inputs.

25. **Can this model guarantee profitable trades?**  
    No. It is an academic experiment. Historical predictive performance does not guarantee future performance or profitability.


## Code-level and project-design questions

26. **Why is the preprocessing inside a Pipeline?**  
    It ensures imputation/scaling are fitted only on each training fold, reducing preprocessing leakage and keeping training and prediction steps consistent.

27. **Why is scaling used only in Logistic Regression?**  
    Logistic Regression is sensitive to feature scales. Tree-based models split on thresholds and generally do not require standardization.

28. **How is the best model selected in `train_model.py`?**  
    Each model is evaluated with 5-fold `TimeSeriesSplit` on the first 80%. Models are ranked by mean balanced accuracy, then mean F1 as a tie-breaker.

29. **Why is the latest 20% not used in cross-validation?**  
    It acts as an untouched final test period. Using it for model selection would make the final estimate optimistic.

30. **What does `class_weight='balanced'` do?**  
    It gives more weight to under-represented classes during fitting, based on their frequencies in the training data.

31. **Why does Random Forest have `n_estimators=400`?**  
    It builds an ensemble of 400 trees. More trees can stabilize ensemble predictions, at the cost of additional computation.

32. **What does `max_depth=5` control?**  
    It limits each tree's depth and helps control model complexity and overfitting.

33. **What is the purpose of `random_state=42`?**  
    It makes the randomized parts of model fitting reproducible for the same software/data environment.

34. **How are the Prediction Lab scenarios generated?**  
    They are illustrative combinations based on historical feature quantiles (for example, 25th and 75th percentiles). They are not real market observations or forecasts.

35. **Are the displayed probabilities guaranteed to be calibrated?**  
    No. They are classifier probability estimates. This project does not include a separate probability-calibration study.

36. **Why is the prediction sometimes close to 50/50?**  
    The model has limited separation for those input values. The interface flags low-separation outputs to discourage overconfidence.

37. **What does feature importance mean in Random Forest?**  
    The plotted impurity-based importance summarizes how much each feature contributes to tree split criteria. It is model-specific and does not prove causation or effect direction.

38. **What is multicollinearity in this dataset?**  
    Some US equity indicators (such as S&P 500, Nasdaq and Dow Jones) move together and are correlated. This can make linear-model coefficients harder to interpret.

39. **Why compare against a majority-class baseline?**  
    It checks whether the trained model performs better than a trivial model that always predicts the most frequent class.

40. **What is the key limitation of the current result?**  
    Holdout accuracy is only modestly above the majority baseline, so the experiment does not establish a reliable or profitable market signal.
