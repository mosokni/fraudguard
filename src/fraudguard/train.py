import argparse
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to the transaction CSV file")
    ap.add_argument("--out",  required=True, help="Where to save the trained model (joblib)")
    ap.add_argument("--threshold", type=float, default=0.3,
                    help="Decision threshold for classifying fraud (default 0.3 — biased toward recall)")
    args = ap.parse_args()

    df = pd.read_csv(args.data)

    # 0=legit, 1=fraud
    if "Class" not in df.columns:
        raise ValueError("Expected target column 'Class' in dataset.")

    # drop exact duplicates so copies of one transaction can't land in both train and test
    df = df.drop_duplicates()

    X = df.drop(columns=["Class"])
    y = df["Class"]

    # stratify to preserve the ~0.17% fraud rate in both splits
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # same reasoning as evaluate.py — see make_models() there
    base_clf = HistGradientBoostingClassifier(
        max_iter=300,            # boosting rounds
        learning_rate=0.05,      # low rate + more rounds generalises better
        max_depth=4,             # shallow to avoid overfitting on the rare fraud class
        class_weight="balanced", # upweights fraud class without oversampling
        random_state=42,
    )

    # boosted trees are overconfident in raw probabilities — isotonic calibration corrects this
    # so the scores fed into the threshold logic actually reflect true fraud likelihood
    pipe = Pipeline([
        ("clf", CalibratedClassifierCV(base_clf, method="isotonic", cv=3)),
    ])

    # PR-AUC not ROC-AUC — with 0.17% fraud, ROC-AUC looks good even on bad models
    print("Running 5-fold CV...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="average_precision", n_jobs=-1)
    print(f"  CV PR-AUC: {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")

    pipe.fit(X_train, y_train)

    probs = pipe.predict_proba(X_test)[:, 1]

    # threshold below 0.5 — missing fraud costs more than a false alarm
    preds = (probs >= args.threshold).astype(int)

    print(f"\nTest PR-AUC : {average_precision_score(y_test, probs):.4f}")
    print(f"Test ROC-AUC: {roc_auc_score(y_test, probs):.4f}")
    print(f"Threshold   : {args.threshold}")
    print(classification_report(y_test, preds, digits=4, target_names=["Legit", "Fraud"]))

    # save the full pipeline so the streamer can load and call predict_proba() directly
    joblib.dump(pipe, args.out)
    print(f"Model saved to {args.out}")

if __name__ == "__main__":
    main()