import pandas as pd
import numpy as np
import re
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Read data
data = pd.read_csv('Modeling Dataset.csv')

# Divide dependent variables and independent variables
y = data.iloc[:, 0]
X_taxonomic = data.iloc[:, 3:7]
X_other = data.iloc[:, 7:]

# Encode categorical variables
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

# Data standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Build a DataFrame
df = pd.DataFrame(X_pca, columns=['PC1', 'PC2'])

# Output
df.to_csv('PCA_untested.csv', index=False)





