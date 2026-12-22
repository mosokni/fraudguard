import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
)
from xgboost import XGBClassifier


def eval_at_threshold(y_true, probs, thr: float):
    # apply the threshold to get binary predictions
    y_pred = (probs >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    # guard against division by zero at extreme thresholds
    # e.g. if the model predicts everything as one class, tp+fp or tp+fn could be 0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall    = tp / (tp + fn) if (tp + fn) else 0.0
    f1        = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {
        "threshold": float(thr),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "precision": float(precision),
        "recall":    float(recall),
        "f1":        float(f1),
    }


def make_models(random_state=42):
    # kept model definitions here so adding or swapping a model
    # doesn't require touching the training/evaluation logic in main()

    # -- Baseline: Logistic Regression --
    # fast and interpretable, and actually competitive here because the
    # V1-V28 PCA features are already roughly linear.
    # RobustScaler over StandardScaler because 'Amount' has a heavy tail —
    # median + IQR scaling means large transactions don't distort the rest
    lr = Pipeline([
        ("scaler", RobustScaler()),
        ("clf", LogisticRegression(
            max_iter=300,
            class_weight="balanced",   # handles class imbalance without resampling
            random_state=random_state,
        ))
    ])

    # -- Challenger: HistGradientBoostingClassifier + Isotonic Calibration --
    # sklearn's LightGBM-style boosted tree. chosen over RandomForest because:
    #   1. faster on wide datasets (300 features x 280k rows)
    #   2. native class_weight="balanced" support, no need for SMOTE
    #   3. shallow trees + low learning rate generalises better on the rare fraud class
    #
    # wrapped in CalibratedClassifierCV with isotonic method because boosted trees
    # tend to be overconfident in their raw probabilities — they rank well but the
    # scores aren't true probabilities. isotonic calibration fixes this so the
    # threshold logic in the dashboard and streamer actually means something.
    base_hgb = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_depth=4,          # shallow to avoid overfitting on the minority class
        class_weight="balanced",
        random_state=random_state,
    )
    # cv=3 here because the full dataset is large enough that 3 folds still gives
    # a reliable calibration without taking forever to train
    hgb_calibrated = CalibratedClassifierCV(base_hgb, method="isotonic", cv=3)

    # -- Extra Trees --
    # averages many randomised trees, so it is less sensitive to the few fraud examples
    # than boosting. min_samples_leaf=2 stops leaves memorising a single transaction
    extra_trees = ExtraTreesClassifier(
        n_estimators=200,
        min_samples_leaf=2,
        random_state=random_state,
    )

    # -- XGBoost --
    # industry-standard benchmark, given the same rounds, rate and depth as hist_gbt
    # so the comparison is like for like. no class weighting: it distorts probabilities
    xgb = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        n_jobs=1,             # cross_val_score already runs the folds in parallel
        random_state=random_state,
    )

    return {
        "logreg":      lr,
        "hist_gbt":    hgb_calibrated,
        "extra_trees": extra_trees,
        "xgboost":     xgb,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data",      required=True,         help="Path to creditcard.csv")
    ap.add_argument("--outdir",    default="models/eval", help="Output directory for metrics/plots")
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--seed",      type=int,   default=42)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)   # create output dir if it doesn't exist

    df = pd.read_csv(args.data)
    if "Class" not in df.columns:
        raise ValueError("Expected target column 'Class' in dataset.")

    # drop exact duplicates so copies of one transaction can't land in both train and test
    df = df.drop_duplicates()

    X = df.drop(columns=["Class"])
    y = df["Class"].astype(int)

    # stratify to preserve the ~0.17% fraud rate in both splits
    # without this, a random split could end up with almost no fraud in the test set
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )

    # after reset_index in stream.py the row index is the tx_id, so this list lets the
    # streamer mark which transactions the models never saw during training
    pd.Series(X_test.index, name="tx_id").to_csv(outdir / "test_ids.csv", index=False)

    models  = make_models(random_state=args.seed)
    summary = {}

    for name, model in models.items():
        print(f"\n--- Training: {name} ---")

        # 5-fold CV on the training set before the final fit
        # using PR-AUC as the scoring metric because ROC-AUC is misleading on
        # imbalanced datasets — a model that rarely predicts fraud can still
        # score 0.97+ ROC-AUC, PR-AUC exposes that
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
        cv_scores = cross_val_score(model, X_train, y_train,
                                    cv=cv, scoring="average_precision", n_jobs=-1)
        print(f"  CV PR-AUC: {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")

        # fit on the full training set and get probabilities on the held-out test set
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_test)[:, 1]   # column 1 = fraud probability

        pr_auc  = average_precision_score(y_test, probs)
        roc_auc = roc_auc_score(y_test, probs)

        # sweep thresholds from 0.1 to 0.9 so the report shows the full
        # precision/recall tradeoff rather than just one operating point
        thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9]
        thr_rows   = [eval_at_threshold(y_test.values, probs, t) for t in thresholds]

        summary[name] = {
            "pr_auc":            float(pr_auc),
            "roc_auc":           float(roc_auc),
            "cv_pr_auc_mean":    float(cv_scores.mean()),
            "cv_pr_auc_std":     float(cv_scores.std()),
            "threshold_results": thr_rows,
        }

        # save the trained pipeline so the streamer can load it directly
        # without needing to redo any preprocessing steps
        joblib.dump(model, outdir / f"{name}.joblib")
        print(f"  Model saved -> {outdir / f'{name}.joblib'}")

        # -- PR Curve --
        # most informative curve for imbalanced data — shows the actual
        # cost of false alarms vs missed fraud at every threshold.
        # a model that predicts everything as fraud gets high recall but
        # terrible precision, the PR curve catches this immediately
        prec, rec, _ = precision_recall_curve(y_test, probs)
        plt.figure(figsize=(7, 5))
        plt.plot(rec, prec, linewidth=2)
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title(f"Precision-Recall Curve  |  {name}  |  PR-AUC = {pr_auc:.4f}")
        plt.tight_layout()
        plt.savefig(outdir / f"pr_curve_{name}.png", dpi=200, bbox_inches="tight")
        plt.close()

        # -- ROC Curve --
        # included because it's standard in the literature and expected in the report,
        # but PR-AUC is what I'm using for model selection
        fpr, tpr, _ = roc_curve(y_test, probs)
        plt.figure(figsize=(7, 5))
        plt.plot(fpr, tpr, linewidth=2)
        plt.plot([0, 1], [0, 1], "k--", linewidth=1)   # diagonal = random classifier baseline
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"ROC Curve  |  {name}  |  ROC-AUC = {roc_auc:.4f}")
        plt.tight_layout()
        plt.savefig(outdir / f"roc_curve_{name}.png", dpi=200, bbox_inches="tight")
        plt.close()

    # -- Save outputs --
    # JSON keeps the full nested structure so it can be reloaded programmatically
    with open(outdir / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # flat CSV is easier to paste into the report or open in Excel
    rows = []
    for name, info in summary.items():
        for r in info["threshold_results"]:
            rows.append({
                "model":   name,
                "pr_auc":  info["pr_auc"],
                "roc_auc": info["roc_auc"],
                "cv_pr_auc_mean": info["cv_pr_auc_mean"],
                **r,
            })
    pd.DataFrame(rows).to_csv(outdir / "evaluation_table.csv", index=False)

    # quick leaderboard in the terminal so I can see the result without opening any files
    print(f"\nEvaluation saved to: {outdir}")
    print(f"{'Model':<20} {'CV PR-AUC':>10} {'PR-AUC':>8} {'ROC-AUC':>9}")
    print("-" * 50)
    for name, info in summary.items():
        print(f"{name:<20} {info['cv_pr_auc_mean']:>10.4f} {info['pr_auc']:>8.4f} {info['roc_auc']:>9.4f}")

    # choose on CV, not test — picking by test score would make the test result optimistic
    best = max(summary, key=lambda n: summary[n]["cv_pr_auc_mean"])
    print(f"\nBest by CV PR-AUC: {best} -> {outdir / f'{best}.joblib'}")


if __name__ == "__main__":
    main()