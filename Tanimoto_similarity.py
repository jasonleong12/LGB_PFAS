import pandas as pd
from sklearn.metrics import pairwise_distances

# Read data
df = pd.read_csv('Fingerprint.csv')
compound_ids = df["CompoundID"]
fingerprints = df.drop("CompoundID", axis=1).values

# Convert to Boolean
fingerprints = fingerprints.astype(bool)

# Calculate Tanimoto similarity
tanimoto_sim = 1 - pairwise_distances(fingerprints, metric="jaccard")

# Bulid a DataFrame
rows = []
n = len(compound_ids)

for i in range(n):
    for j in range(i + 1, n):
        rows.append({
            "Compound1": compound_ids[i],
            "Compound2": compound_ids[j],
            "TanimotoSimilarity": tanimoto_sim[i, j]
        })

# Save results
sim_long_df = pd.DataFrame(rows)
sim_long_df.to_csv("tanimoto_similarity_long.csv", index=False)

