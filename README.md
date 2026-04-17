# Learning-Curves-Diagnostic

# Learning Curve Diagnostic Analysis

## Project Overview
This project implements a learning curve diagnostic for a Logistic Regression model trained on telecom churn data. The goal is to evaluate the model's performance relative to the training set size and diagnose whether the model suffers from high bias or high variance.

## Diagnostic Results
Below is the analysis based on the generated learning curves:

### 1. Bias vs. Variance Tradeoff
Based on the learning curve shape, the model primarily suffers from **High Bias (Underfitting)**. The training and validation scores converge quickly at a relatively low F1-score. There is a very narrow gap between the two curves, suggesting the model is not complex enough to capture the underlying patterns in the data.

### 2. Impact of Data Collection
Collecting more data is **unlikely** to significantly improve validation performance. Since the curves have already flattened out and converged, the model has reached its learning capacity. Adding more samples will not help a model that is inherently too simple for the task.

### 3. Model Complexity
Increasing model complexity (e.g., adding polynomial features, interaction terms, or switching to a more flexible model like Random Forest or XGBoost) would **likely help**. A more complex model could better fit the training data and potentially achieve a higher performance ceiling before plateauing.

### 4. Recommended Next Steps
* **Feature Engineering:** Create interaction features or polynomial terms to provide more signal to the Logistic Regression.
* **Model Selection:** Test non-linear models (like Support Vector Machines or Gradient Boosting) that can capture more complex relationships.
* **Hyperparameter Tuning:** Experiment with different regularization strengths (C-parameter) to find a better balance.

## Constraints Followed
- **Metric:** Used F1-Score due to class imbalance in the churn dataset.
- **Cross-Validation:** Implemented `StratifiedKFold` to maintain class distribution.
- **Visuals:** Plot includes mean scores and shaded regions representing +/- 1 standard deviation.