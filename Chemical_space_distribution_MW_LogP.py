import pandas as pd
import numpy as np
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import re

# Read data
data = pd.read_csv('Modeling Dataset.csv')

mw_logp = data[['MW', 'LogP', 'CAS']].copy()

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
X_train, X_test, y_train, y_test, mw_logp_train, mw_logp_test = train_test_split(X, y, mw_logp, test_size=0.2, random_state=42)

# Add tag columns
mw_logp_train['set'] = 'train'
mw_logp_test['set'] = 'test'

# Save results
mw_logp_combined = pd.concat([mw_logp_train, mw_logp_test], axis=0)
mw_logp_combined.to_csv('MW_LogP_by_set1.csv', index=False)

# Data standardization
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# PCA
pca = PCA(n_components=2)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

# Build a dataframe
train_df = pd.DataFrame(X_train_pca, columns=['PC1', 'PC2'])
train_df['set'] = 'train'
test_df = pd.DataFrame(X_test_pca, columns=['PC1', 'PC2'])
test_df['set'] = 'test'

# Output
pca_combined_df = pd.concat([train_df, test_df], ignore_index=True)
pca_combined_df.to_csv('PCA_train_test.csv', index=False)


