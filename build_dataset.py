import pandas as pd

counts_path = r"C:\Users\krist\Desktop\VS\Mgr\ML\project\sra.gene_sums.SRP107565.G029"

df = pd.read_csv(counts_path, sep="\t", comment="#")

gene_col = df.columns[0]
X = df.drop(columns=[gene_col])

expr_feat = pd.DataFrame({
    "gene_id": df[gene_col],
    "expr_mean": X.mean(axis=1),
    "expr_median": X.median(axis=1),
    "expr_std": X.std(axis=1),
    "expr_max": X.max(axis=1),
    "expr_q95": X.quantile(0.95, axis=1),
    "expr_zero_frac": (X == 0).mean(axis=1),
    "expr_nonzero_frac": (X > 0).mean(axis=1),
})
expr_feat.to_csv("C:\\Users\\krist\\Desktop\\VS\\Mgr\\ML\\project\\expression_features.csv", index=False)
print(expr_feat.head())
print("Saved expression_features.csv", expr_feat.shape)
