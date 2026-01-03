import argparse
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, classification_report


DROP_COLS_DEFAULT = ["gene_id", "gene_id_base", "gene_type", "chrom", "strand"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="final_dataset.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--C", type=float, default=0.05)
    ap.add_argument("--topk", type=int, default=0, help="If >0, select top-k features by LASSO importance instead of non-zero selection")
    args = ap.parse_args()

   
    df = pd.read_csv(args.data)

    if "label" not in df.columns:
        raise ValueError("Dataset must contain column 'label'.")

    y = df["label"].astype(str)

    drop_cols = [c for c in DROP_COLS_DEFAULT if c in df.columns] + ["label"]
    X_raw = df.drop(columns=drop_cols, errors="ignore")


    X = X_raw.select_dtypes(include=[np.number]).copy()

 
    non_numeric_left = [c for c in X_raw.columns if c not in X.columns]
    if non_numeric_left:
        print("Dropped non-numeric columns from X:", non_numeric_left)

    print("Loaded:", args.data)
    print("X shape:", X.shape)
    print("Label counts:\n", y.value_counts())

    if X.shape[1] == 0:
        raise ValueError("No numeric feature columns found after dropping meta columns.")

 
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=y
    )

    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_test_enc = le.transform(y_test)


    # LASSO selection 
    lasso_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("lasso", LogisticRegression(
            penalty="l1",
            solver="saga",
            C=args.C,
            max_iter=8000,
            multi_class="multinomial",
            class_weight="balanced",
            n_jobs=-1,
            random_state=args.seed
        ))
    ])

    lasso_pipe.fit(X_train, y_train_enc)

    coef = lasso_pipe.named_steps["lasso"].coef_  
    importance = np.mean(np.abs(coef), axis=0)
    feat_imp = pd.Series(importance, index=X.columns).sort_values(ascending=False)

    if args.topk and args.topk > 0:
        selected = feat_imp.head(args.topk).index.tolist()
        rule = f"top-{args.topk}"
    else:
        selected = feat_imp[feat_imp > 0].index.tolist()
        rule = "non-zero"

    if not selected:
        selected = feat_imp.head(5).index.tolist()
        rule = "fallback top-5"

    print("\nLASSO selection rule:", rule)
    print(f"Selected {len(selected)} / {X.shape[1]} features:")
    print(selected)


    # HistGB: all features
    hist_all = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.1,
            random_state=args.seed
        ))
    ])

    hist_all.fit(X_train, y_train_enc)
    pred_all = hist_all.predict(X_test)
    f1_all = f1_score(y_test_enc, pred_all, average="macro")

    # HistGB: selected features
    hist_sel = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.1,
            random_state=args.seed
        ))
    ])

    hist_sel.fit(X_train[selected], y_train_enc)
    pred_sel = hist_sel.predict(X_test[selected])
    f1_sel = f1_score(y_test_enc, pred_sel, average="macro")

   
    print("\n==================== RESULTS ====================")
    print("HistGB (ALL features) macro-F1:    ", round(f1_all, 6))
    print("HistGB (LASSO-selected) macro-F1:  ", round(f1_sel, 6))

    print("\nClassification report (ALL features):")
    print(classification_report(
        le.inverse_transform(y_test_enc),
        le.inverse_transform(pred_all),
        digits=4
    ))

    print("\nClassification report (LASSO-selected):")
    print(classification_report(
        le.inverse_transform(y_test_enc),
        le.inverse_transform(pred_sel),
        digits=4
    ))


if __name__ == "__main__":
    main()
