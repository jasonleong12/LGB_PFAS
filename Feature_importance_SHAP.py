import re
import shap
import os
import pandas as pd
import numpy as np
import lightgbm as lgb
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import pearsonr

# Read data
data = pd.read_csv('Modeling Dataset.csv')

# Divide dependent variables and independent variables
y = data.iloc[:, 0]
X_taxonomic = data.iloc[:, 3:7]
X_other = data.iloc[:, 7:]

for col in X_taxonomic.columns:
    X_taxonomic[col] = X_taxonomic[col].astype('category').cat.codes

# Eliminate constant features
constant_columns = X_other.columns[X_other.nunique() == 1]
X_other = X_other.drop(constant_columns, axis=1)

# Eliminate semi-constant features
threshold = 0.8
highly_similar_columns = []
for col in X_other.columns:
    most_common_count = X_other[col].value_counts().max()
    if most_common_count / len(X_other) >= threshold:
        highly_similar_columns.append(col)
X_other = X_other.drop(highly_similar_columns, axis=1)

# Eliminate features that exhibit high intercorrelation
corr_matrix = X_other.corr().abs()
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(np.bool_))
to_drop = [column for column in upper.columns if any(upper[column] > 0.95)]
X_other = X_other.drop(to_drop, axis=1)

# Merged independent variables
X = pd.concat([X_taxonomic, X_other], axis=1)

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Set model hyperparameters
model = lgb.LGBMRegressor(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=5,
    num_leaves=32,
    subsample=0.7,
    colsample_bytree=0.7,
    reg_alpha=5,
    reg_lambda=5,
    random_state=42
)

# Model training
model.fit(X_train, y_train)

# Set path
save_dir = "./plot"
os.makedirs(save_dir, exist_ok=True)

# Create an explainer
explainer = shap.Explainer(model.booster_)
shap_values = explainer(X_test)

# Summary plot generation
shap.summary_plot(shap_values.values, X_test, plot_type="dot", show=False)
plt.savefig(os.path.join(save_dir, "summary_dot.jpg"), dpi=600, bbox_inches='tight')
plt.close()

mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
shap_importance_df = pd.DataFrame({
    'Feature': X_test.columns,
    'Mean_Absolute_SHAP': mean_abs_shap
}).sort_values(by='Mean_Absolute_SHAP', ascending=False)

# Get the top 20 important features
top20_features = shap_importance_df['Feature'].iloc[:20].values
top20_indices = [X_test.columns.get_loc(feat) for feat in top20_features]

# Get the SHAP values ​​of the top 20 features
top20_shap_values = shap_values.values[:, top20_indices]
top20_shap_df = pd.DataFrame(top20_shap_values, columns=[f"SHAP_{feat}" for feat in top20_features])
top20_feature_values = X_test[top20_features].reset_index(drop=True)
combined_df = pd.concat([top20_feature_values, top20_shap_df], axis=1)

# Save resluts
combined_df.to_csv(os.path.join(save_dir, "top20_feature_values_and_shap.csv"), index=False)

