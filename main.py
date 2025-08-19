import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.inspection import permutation_importance
# --- 1. Synthetic Data Generation ---
np.random.seed(42)  # for reproducibility
n_samples = 500
data = {
    'tenure': np.random.randint(1, 60, size=n_samples),  # Months subscribed
    'avg_session_duration': np.random.uniform(5, 120, size=n_samples),  # Minutes
    'customer_service_calls': np.random.poisson(2, size=n_samples),  # Number of calls
    'monthly_bill': np.random.uniform(20, 100, size=n_samples),  # Dollars
    'churned': np.random.binomial(1, 0.2, size=n_samples)  # 0: No churn, 1: Churn
}
df = pd.DataFrame(data)
# --- 2. Data Analysis and Model Training ---
X = df.drop('churned', axis=1)
y = df['churned']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.2f}")
# --- 3. Feature Importance ---
result = permutation_importance(model, X_test, y_test, n_repeats=30, random_state=42)
importance = result.importances_mean
feature_names = X.columns
sorted_idx = np.argsort(importance)[::-1]
top_3_features = [feature_names[i] for i in sorted_idx[:3]]
print("\nTop 3 Most Influential Features:")
for i in range(3):
    print(f"{i+1}. {top_3_features[i]}")
# --- 4. Visualization ---
plt.figure(figsize=(10, 6))
sns.barplot(x=importance[sorted_idx][:10], y=feature_names[sorted_idx][:10])
plt.title('Feature Importance (Permutation)')
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.tight_layout()
plt.savefig('feature_importance.png')
print("Plot saved to feature_importance.png")
# --- 5. Explainability (Partial Dependence Plots - Example for one feature)---
# Note:  For true explainability, more sophisticated methods like SHAP values are recommended.
# This is a simplified example using a partial dependence plot for one feature.
plt.figure(figsize=(10,6))
sns.regplot(x='tenure', y='churned', data=df, logistic=True)
plt.title('Partial Dependence Plot: Tenure vs Churn Probability')
plt.xlabel('Tenure (Months)')
plt.ylabel('Churn Probability')
plt.tight_layout()
plt.savefig('partial_dependence_plot.png')
print("Plot saved to partial_dependence_plot.png")