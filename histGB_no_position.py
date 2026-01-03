import argparse
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, classification_report, confusion_matrix

import matplotlib.pyplot as plt


DROP_COLS_DEFAULT = [
    "gene_id",
    "gene_id_base",
    "gene_type",
    "chrom",
    "strand",
    "gene_start",   
    "gene_end",     
]


def save_confusion_matrix(cm: np.ndarray, labels: list[str], out_path: str, title: str):
    """
    Save a confusion matrix plot to PNG.
    cm: confusion matrix (rows=true, cols=pred)
    labels: class names in the same order as cm axes
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest")
    ax.set_title(title)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)

    ax.set_xlabel("Predikovaná trieda")
    ax.set_ylabel("Skutočná trieda")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black"
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="final_dataset.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--C", type=float, default=0.05)
    ap.add_argument("--topk", type=int, default=0,
                    help="If >0, select top-k features by LASSO importance")
    ap.add_argument("--cm-prefix", default="confusion_matrix",
                    help="Prefix for saved confusion matrix PNGs")
    args = ap.parse_args()

   
    df = pd.read_csv(args.data)

    if "label" not in df.columns:
        raise ValueError("Dataset must contain column 'label'.")

    y = df["label"].astype(str)

    # Drop meta + genomic position columns + label
    drop_cols = [c for c in DROP_COLS_DEFAULT if c in df.columns] + ["label"]
    X_raw = df.drop(columns=drop_cols, errors="ignore")

    # Keep only numeric features
    X = X_raw.select_dtypes(include=[np.number]).copy()

    dropped_non_numeric = [c for c in X_raw.columns if c not in X.columns]
    if dropped_non_numeric:
        print("Dropped non-numeric columns:", dropped_non_numeric)

    print("Loaded:", args.data)
    print("X shape:", X.shape)
    print("Label counts:\n", y.value_counts())

    if X.shape[1] == 0:
        raise ValueError("No numeric feature columns left after filtering.")

    # Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=y
    )

    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_test_enc = le.transform(y_test)


    labels = list(le.classes_) 

   
    # LASSO feature selection 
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


    # HistGB – ALL FEATURES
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

    # HistGB – LASSO-SELECTED FEATURES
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
    print("HistGB (ALL features, no positions) macro-F1:    ", round(f1_all, 6))
    print("HistGB (LASSO-selected, no positions) macro-F1:  ", round(f1_sel, 6))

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

    
    # Confusion matrices 
    cm_all = confusion_matrix(y_test_enc, pred_all, labels=list(range(len(labels))))
    cm_sel = confusion_matrix(y_test_enc, pred_sel, labels=list(range(len(labels))))

    out_all = f"{args.cm_prefix}_all.png"
    out_sel = f"{args.cm_prefix}_lasso_selected.png"

    save_confusion_matrix(
        cm_all, labels, out_all,
        title="Confusion matrix – HistGB (všetky príznaky)"
    )
    save_confusion_matrix(
        cm_sel, labels, out_sel,
        title="Confusion matrix – HistGB (LASSO-vybrané príznaky)"
    )

    print("\nSaved confusion matrices:")
    print(" -", out_all)
    print(" -", out_sel)


if __name__ == "__main__":
    main()
