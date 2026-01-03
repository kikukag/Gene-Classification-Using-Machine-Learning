import argparse
import warnings

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

warnings.filterwarnings("ignore")


STRUCTURE_FEATURES = [
    "gene_length",
    "exon_count",
    "exonic_length",
    "intronic_length",
    "exon_mean_length",
    "exon_median_length",
    "exon_max_length",
    "exonic_fraction",
]

EXPRESSION_FEATURES = [
    "expr_mean",
    "expr_median",
    "expr_std",
    "expr_max",
    "expr_q95",
    "expr_zero_frac",
    "expr_nonzero_frac",
]


def load_dataset(path: str) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)

   
    drop_cols = ["gene_id", "gene_id_base", "gene_type", "chrom", "strand"]
    feat_df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    if "label" not in df.columns:
        raise ValueError("final_dataset.csv must contain 'label' column.")

    y = df["label"].astype(str)
    return feat_df, y


def ensure_columns(X: pd.DataFrame, cols: list[str], name: str):
    missing = sorted(set(cols) - set(X.columns))
    if missing:
        raise ValueError(f"Missing columns for feature set '{name}': {missing}")


def get_models(seed: int):
    models = {}

    # Logistic Regression 
    models["logreg"] = LogisticRegression(
        max_iter=5000,
        n_jobs=-1,
        class_weight="balanced",
        multi_class="auto",
    )

    # Random Forest
    models["rf"] = RandomForestClassifier(
        n_estimators=400,
        random_state=seed,
        n_jobs=-1,
        class_weight="balanced_subsample",
        max_depth=None,
    )

    # Histogram Gradient Boosting (fast, no external deps)
    models["histgb"] = HistGradientBoostingClassifier(
        random_state=seed,
        max_depth=None,
        learning_rate=0.1,
        max_iter=300,
    )

    # LightGBM 
    try:
        from lightgbm import LGBMClassifier
        models["lightgbm"] = LGBMClassifier(
            objective="multiclass",
            n_estimators=600,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=seed,
        )
    except Exception:
        pass

    return models


def fit_eval_one(
    model_name: str,
    model,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train_enc: np.ndarray,
    y_test_enc: np.ndarray,
    label_encoder: LabelEncoder,
    verbose: bool = False,
):
   
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", model),
    ])

    pipe.fit(X_train, y_train_enc)
    pred = pipe.predict(X_test)

    macro_f1 = f1_score(y_test_enc, pred, average="macro")

    if verbose:
        print(f"\n=== {model_name} ===")
        print("Macro-F1:", macro_f1)
        print(classification_report(
            label_encoder.inverse_transform(y_test_enc),
            label_encoder.inverse_transform(pred),
            digits=4
        ))

 
    importances = None
    try:
        m = pipe.named_steps["model"]
        if hasattr(m, "feature_importances_"):
            importances = m.feature_importances_
        elif hasattr(m, "coef_"):
            coef = np.abs(m.coef_)
            importances = coef.mean(axis=0)
    except Exception:
        pass

    return macro_f1, pipe, importances


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="final_dataset.csv")
    ap.add_argument("--out", default="results.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    X_all, y = load_dataset(args.data)

    ensure_columns(X_all, STRUCTURE_FEATURES, "structure")
    ensure_columns(X_all, EXPRESSION_FEATURES, "expression")

    feature_sets = {
        "structure": STRUCTURE_FEATURES,
        "expression": EXPRESSION_FEATURES,
        "combined": STRUCTURE_FEATURES + EXPRESSION_FEATURES,
    }

   
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train_all, X_test_all, y_train, y_test = train_test_split(
        X_all, y_enc, test_size=0.2, random_state=args.seed, stratify=y_enc
    )

    models = get_models(args.seed)

    rows = []
    best_by_set = {}

    for fs_name, cols in feature_sets.items():
        X_train = X_train_all[cols]
        X_test = X_test_all[cols]

        print(f"\n### Feature set: {fs_name} ({len(cols)} features) ###")

        for mname, model in models.items():
            macro_f1, pipe, importances = fit_eval_one(
                model_name=f"{mname}/{fs_name}",
                model=model,
                X_train=X_train,
                X_test=X_test,
                y_train_enc=y_train,
                y_test_enc=y_test,
                label_encoder=le,
                verbose=args.verbose,
            )

            rows.append({
                "feature_set": fs_name,
                "model": mname,
                "macro_f1": macro_f1,
                "n_features": len(cols),
            })

          
            if fs_name not in best_by_set or macro_f1 > best_by_set[fs_name]["macro_f1"]:
                best_by_set[fs_name] = {"macro_f1": macro_f1, "model": mname}

          
            if importances is not None and args.verbose:
                imp = pd.Series(importances, index=cols).sort_values(ascending=False).head(10)
                print("Top-10 importance:\n", imp)

    res = pd.DataFrame(rows).sort_values(["feature_set", "macro_f1"], ascending=[True, False])
    res.to_csv(args.out, index=False)

    print("\n====================")
    print("Saved results to:", args.out)
    print("\nBest model per feature set:")
    for fs, info in best_by_set.items():
        print(f"- {fs}: {info['model']} (macro_f1={info['macro_f1']:.4f})")

    print("\nTop results table:")
    print(res.groupby("feature_set").head(3).to_string(index=False))


if __name__ == "__main__":
    main()
