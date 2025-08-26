import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import pearsonr
import re

# Read data
data = pd.read_csv('Modeling Dataset')

# Divide dependent variables and independent variables
y = data.iloc[:, 0]
X_taxonomic_raw = data.iloc[:, 3:7]
X_other = data.iloc[:, 7:]

phylum_categories = X_taxonomic_raw['Phylum'].astype('category').cat.categories
class_categories = X_taxonomic_raw['Class'].astype('category').cat.categories
order_categories = X_taxonomic_raw['Order'].astype('category').cat.categories
family_categories = X_taxonomic_raw['Family'].astype('category').cat.categories

X_taxonomic = pd.DataFrame()

X_taxonomic['Phylum'] = pd.Categorical(X_taxonomic_raw['Phylum'], categories=phylum_categories).codes
X_taxonomic['Class'] = pd.Categorical(X_taxonomic_raw['Class'], categories=class_categories).codes
X_taxonomic['Order'] = pd.Categorical(X_taxonomic_raw['Order'], categories=order_categories).codes
X_taxonomic['Family'] = pd.Categorical(X_taxonomic_raw['Family'], categories=family_categories).codes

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

# Define the parameter grid to search
param_grid = {
    'n_estimators': [100, 200, 300],
    'learning_rate': [0.01, 0.05, 0.1],
    'max_depth': [3, 5, 7],
    'num_leaves': [20, 32, 50],
    'subsample': [0.6, 0.7, 0.8],
    'colsample_bytree': [0.6, 0.7, 0.8],
    'reg_alpha': [0, 5, 10],
    'reg_lambda': [0, 5, 10]
}

# Define the base model
base_model = lgb.LGBMRegressor(
    objective='regression',
    random_state=42
)

# Grid search combined with cross validation
grid_search = GridSearchCV(
    estimator=base_model,
    param_grid=param_grid,
    cv=5,
    scoring='neg_mean_squared_error',
    verbose=1,  
    n_jobs=-1
)

# Performing a grid search
grid_search.fit(X_train, y_train)

# Output the best hyperparameter combination
for param, value in grid_search.best_params_.items():
    print(f"{param}: {value}")

# Get the best model
best_model = grid_search.best_estimator_

# Model prediction
y_train_pred = best_model.predict(X_train)
y_test_pred = best_model.predict(X_test)

# Evaluate model performance
train_mse = mean_squared_error(y_train, y_train_pred)
train_r2 = r2_score(y_train, y_train_pred)
test_mse = mean_squared_error(y_test, y_test_pred)
test_r2 = r2_score(y_test, y_test_pred)

print(f"Training MSE: {train_mse}")
print(f"Training R²: {train_r2}")
print(f"Test MSE: {test_mse}")
print(f"Test R²: {test_r2}")

# Model application
# Read untested data
X_new = pd.read_csv('Untested Dataset.csv')

# Processing categorical variables (consistent with training)
X_new['Phylum'] = pd.Categorical(X_new['Phylum'], categories=phylum_categories).codes
X_new['Class'] = pd.Categorical(X_new['Class'], categories=class_categories).codes
X_new['Order'] = pd.Categorical(X_new['Order'], categories=order_categories).codes
X_new['Family'] = pd.Categorical(X_new['Family'], categories=family_categories).codes

# Make sure the column order is consistent with the training set (use the feature names of the trained model)
X_new = X_new[best_model.feature_name_]

# Execute predictions
y_pred = best_model.predict(X_new)

# Save prediction results
output_df = X_new.copy()
output_df['Predicted_Toxicity'] = y_pred
output_df.to_csv('predicted_toxicity_results.csv', index=False)
