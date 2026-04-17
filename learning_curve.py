import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import learning_curve, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Load dataset
df = pd.read_csv('telecom_churn.csv')

# Handle categorical variables using Label Encoding
le = LabelEncoder()
for col in ['gender', 'contract_type', 'internet_service', 'payment_method']:
    df[col] = le.fit_transform(df[col])

# Feature selection and target definition
X = df.drop(['customer_id', 'churned'], axis=1)
y = df['churned']

# Scale features to improve Logistic Regression convergence
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Initialize model and Stratified Cross-Validation
model = LogisticRegression(max_iter=1000)
cv = StratifiedKFold(n_splits=5)

# Calculate learning curves with F1-score as the metric
train_sizes, train_scores, test_scores = learning_curve(
    estimator=model,
    X=X_scaled,
    y=y,
    train_sizes=np.linspace(0.1, 1.0, 5),
    cv=cv,
    scoring='f1'
)

# Compute mean and standard deviation for scores
train_mean = np.mean(train_scores, axis=1)
train_std = np.std(train_scores, axis=1)
test_mean = np.mean(test_scores, axis=1)
test_std = np.std(test_scores, axis=1)

# Plotting the Learning Curves
plt.figure(figsize=(10, 6))
plt.plot(train_sizes, train_mean, 'o-', color="red", label="Training score")
plt.plot(train_sizes, test_mean, 'o-', color="green", label="Cross-validation score")

# Add shaded regions for confidence bands (+/- 1 standard deviation)
plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color="red")
plt.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, alpha=0.1, color="green")

# Final plot styling
plt.title("Learning Curves Diagnostic (Logistic Regression)")
plt.xlabel("Training Set Size")
plt.ylabel("F1 Score")
plt.legend(loc="best")
plt.grid(True)

# Save the plot as an artifact for submission
plt.savefig('learning_curve_plot.png')
plt.show()
