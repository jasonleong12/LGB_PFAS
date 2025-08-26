import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.covariance import MinCovDet
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore", category=UserWarning, message="The covariance matrix associated to your dataset is not full rank")

def handle_rank_deficiency(X_train, X_test, X_ext=None, var_threshold=0.01, pca_variance=0.95):
    # Remove features with low variance
    var_selector = VarianceThreshold(threshold=var_threshold)
    X_train_fs = var_selector.fit_transform(X_train)
    X_test_fs = var_selector.transform(X_test)
    
    if X_ext is not None:
        X_ext_fs = var_selector.transform(X_ext)
    else:
        X_ext_fs = None
    
    # Check if PCA is needed
    n_samples, n_features = X_train_fs.shape
    if n_samples < n_features * 5 or np.linalg.matrix_rank(X_train_fs) < n_features:
        pca = PCA(n_components=pca_variance, svd_solver='full')
        X_train_pca = pca.fit_transform(X_train_fs)
        X_test_pca = pca.transform(X_test_fs)
        
        if X_ext_fs is not None:
            X_ext_pca = pca.transform(X_ext_fs)
        else:
            X_ext_pca = None
        return X_train_pca, X_test_pca, X_ext_pca
    
    return X_train_fs, X_test_fs, X_ext_fs

def mahalanobis_distance(X, center, inv_cov):
    diff = X - center
    return np.sqrt(np.einsum('ij,ij->i', diff @ inv_cov, diff))

def main():
    # Read data
    data = pd.read_csv('Modeling Dataset.csv')
    y = data.iloc[:, 0]
    X_taxonomic = data.iloc[:, 3:7]
    X_other = data.iloc[:, 7:]

    taxonomy_order = {}
    for col in X_taxonomic.columns:
        unique_vals = data[col].unique()
        if len(unique_vals) > 1:
            taxonomy_order[col] = sorted(unique_vals)
        else:
            taxonomy_order[col] = list(unique_vals)
    
    encoder = OrdinalEncoder(categories=[taxonomy_order.get(col, []) for col in X_taxonomic.columns])
    X_tax_encoded = encoder.fit_transform(X_taxonomic)
    X_tax_encoded = pd.DataFrame(X_tax_encoded, columns=X_taxonomic.columns)
    
    # Merged independent variables
    X = pd.concat([X_tax_encoded, X_other], axis=1)
    
    # Data splitting and standardization
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Deal with missing covariance matrix rank
    X_train_proc, X_test_proc, _ = handle_rank_deficiency(
        X_train_scaled, X_test_scaled, 
        var_threshold=0.01, 
        pca_variance=0.95
    )
    
    # Application Domain Evaluation Based on Mahalanobis Distance
    robust_cov = MinCovDet(support_fraction=0.75).fit(X_train_proc)
    center = robust_cov.location_
    inv_cov = robust_cov.precision_
    dist_train = mahalanobis_distance(X_train_proc, center, inv_cov)
    dist_test = mahalanobis_distance(X_test_proc, center, inv_cov)
    
    # Calculate the threshold
    threshold = np.percentile(dist_train, 95)
    print(f"Threshold (95% percentile): {threshold:.4f}")
    print(f"The proportion of the training set in the AD: {np.mean(dist_train <= threshold):.2%}")
    print(f"The proportion of the test set in the AD: {np.mean(dist_test <= threshold):.2%}")
    
    # External data evaluation
    external_data = pd.read_csv('the_Great_lake.csv')
    
    # Check the consistency of data columns
    assert list(external_data.columns[1:5]) == list(X_taxonomic.columns),"Taxonomic columns mismatch!"
    assert list(external_data.columns[5:]) == list(X_other.columns), "Other feature columns mismatch!"
    cas_numbers = external_data.iloc[:, 0].values  
    X_tax_external = external_data.iloc[:, 1:5]
    X_other_external = external_data.iloc[:, 5:]
    
    # Use encoder and normalizer for the training set
    X_tax_encoded_external = encoder.transform(X_tax_external)
    X_tax_encoded_external = pd.DataFrame(X_tax_encoded_external, columns=X_tax_external.columns)
    X_external = pd.concat([X_tax_encoded_external, X_other_external], axis=1)
    X_external_scaled = scaler.transform(X_external)
    
    # Deal with missing rank in external data
    _, _, X_external_proc = handle_rank_deficiency(
        X_train_scaled, X_test_scaled, X_external_scaled,
        var_threshold=0.01,
        pca_variance=0.95
    )
    
    # Calculate Mahalanobis distance of external data
    dist_external = mahalanobis_distance(X_external_proc, center, inv_cov)
    print(f"The proportion of the external set in the AD: {np.mean(dist_external <= threshold):.2%}")
    
    # Build a DataFrame
    ad_results = pd.DataFrame({
        'Dataset': ['Training'] * len(dist_train) + ['Test'] * len(dist_test) + ['External'] * len(dist_external),
        'Mahalanobis_Distance': np.concatenate([dist_train, dist_test, dist_external]),
        'In_AD': np.concatenate([
            dist_train <= threshold,
            dist_test <= threshold,
            dist_external <= threshold
        ])
    })
    ad_results['CAS_Number'] = np.nan
    ad_results.loc[ad_results['Dataset'] == 'External', 'CAS_Number'] = cas_numbers
    
    # Rearrange column order
    ad_results = ad_results[['Dataset', 'CAS_Number', 'Mahalanobis_Distance', 'In_AD']]
    
    # Save results
    ad_results.to_csv('application_domain_results.csv', index=False)
    
    # Output external dataset evaluation results
    external_results = ad_results[ad_results['Dataset'] == 'External'].copy()
    external_results = external_results.sort_values('Mahalanobis_Distance', ascending=False)
    external_results['Threshold_Percentage'] = (external_results['Mahalanobis_Distance'] / threshold) * 100  
    external_results.to_csv('external_domain_results.csv', index=False)
    
if __name__ == "__main__":
    main()
