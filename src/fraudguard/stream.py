import argparse
import time
import os
import pandas as pd
from predict import load_model, score_dataframe


def risk_label(p: float, threshold: float) -> str:
    # anything >= 0.8 is always HIGH regardless of where the threshold is set
    # between threshold and 0.8 is MEDIUM, below threshold is LOW
    if p >= max(0.8, threshold):
        return "HIGH"
    if p >= threshold:
        return "MEDIUM"
    return "LOW"


def main():
    # CLI arguments so I can change config without editing the code each time
    ap = argparse.ArgumentParser()
    ap.add_argument("--data",      required=True,  help="CSV file containing transactions (e.g., data/creditcard.csv)")
    ap.add_argument("--model",     required=True,  help="Path to saved model (joblib)")
    ap.add_argument("--speed",     type=float, default=1.0,  help="events per second")
    ap.add_argument("--limit",     type=int,   default=200,  help="number of events to stream")
    ap.add_argument("--threshold", type=float, default=0.5,  help="alert threshold for fraud probability")
    ap.add_argument("--out",       default="data/stream_results.csv", help="output log file for dashboard")
    ap.add_argument("--append",    action="store_true", help="append to output log instead of overwriting")
    ap.add_argument("--sample",    choices=["head", "random"], default="random",
                    help="how to pick streamed rows (random is better for demos, head for debugging)")
    ap.add_argument("--seed",      type=int, default=42, help="random seed when --sample random")
    ap.add_argument("--batch",     action="store_true",
                    help="score everything at once instead of streaming row by row")
    ap.add_argument("--test-ids",  help="test_ids.csv from evaluate.py; marks rows the model never trained on")
    args = ap.parse_args()

    # load the dataset and assign a stable numeric tx_id to each row
    # so I can match predictions back to the original row for the true label
    df = pd.read_csv(args.data)
    df = df.reset_index(drop=False).rename(columns={"index": "tx_id"})

    # some test files won't have ground truth labels, so check upfront
    has_label = "Class" in df.columns

    # drop the label column from the feature matrix — model never saw it during training
    feature_cols = [c for c in df.columns if c != "Class"]
    X = df[feature_cols].copy()

    # cap at the dataset size in case --limit is larger than the file
    n = min(args.limit, len(X))
    if args.sample == "random":
        # random gives a realistic fraud rate across the stream
        X_stream = X.sample(n=n, random_state=args.seed)
    else:
        # head is useful for deterministic debugging — same rows every run
        X_stream = X.head(n)

    # fail early if the model file doesn't exist rather than crashing mid-stream
    if not os.path.exists(args.model):
        print(f"Error: model file not found at '{args.model}'")
        print("Run train.py or evaluate.py first to generate a model.")
        return

    model = load_model(args.model)
    test_ids = set(pd.read_csv(args.test_ids)["tx_id"]) if args.test_ids else None

    # make sure the output directory exists before we start writing
    out_dir = os.path.dirname(args.out) or "."
    os.makedirs(out_dir, exist_ok=True)

    # header logic — only ever want one header row at the top of the file
    if not args.append:
        # fresh run, delete the old file so we start clean
        if os.path.exists(args.out):
            os.remove(args.out)
        write_header = True
    else:
        # append mode — write header only if the file doesn't exist yet
        write_header = not os.path.exists(args.out)

    if args.batch:
        # same columns as the streaming loop below, so the dashboard reads either
        out = X_stream[["tx_id"]].copy()
        out["fraud_probability"] = score_dataframe(model, X_stream.drop(columns=["tx_id"]))["fraud_probability"]
        out["threshold"] = args.threshold
        out["alert"] = (out["fraud_probability"] >= args.threshold).astype(int)
        out["risk"] = out["fraud_probability"].apply(risk_label, threshold=args.threshold)
        if has_label:
            out["true_label"] = df.loc[out.index, "Class"]
        if test_ids is not None:
            out["split"] = out["tx_id"].isin(test_ids).map({True: "test", False: "seen"})
        out.to_csv(args.out, mode="a", header=write_header, index=False)
        print(f"Scored {len(out):,} transactions, {out['alert'].sum():,} alerts -> {args.out}")
        return

    # convert events-per-second into a sleep delay between rows
    # clamp speed to avoid division by zero
    delay = 1.0 / max(args.speed, 0.0001)

    for row in X_stream.to_dict(orient="records"):
        tx_id = int(row.get("tx_id"))

        # remove tx_id before scoring — it wasn't in the training data
        # leaving it in would cause a feature mismatch
        model_row = {k: v for k, v in row.items() if k != "tx_id"}
        row_df = pd.DataFrame([model_row])

        # predict_proba returns [prob_legit, prob_fraud] — take the fraud column
        p = float(model.predict_proba(row_df)[:, 1][0])

        alert = int(p >= args.threshold)
        risk  = risk_label(p, args.threshold)

        # look up the ground truth label using tx_id as the key
        true_label = None
        if has_label:
            true_label = int(df.loc[df["tx_id"] == tx_id, "Class"].iloc[0])

        # print to console so I can watch the stream live during a demo
        print(f"tx={tx_id}  prob={p:.4f}  threshold={args.threshold:.2f}  alert={alert}  risk={risk}")

        # build the output row — only include true_label if we have it
        out_row = {
            "tx_id":             tx_id,
            "fraud_probability": p,
            "threshold":         args.threshold,
            "alert":             alert,
            "risk":              risk,
        }
        if has_label:
            out_row["true_label"] = true_label
        if test_ids is not None:
            out_row["split"] = "test" if tx_id in test_ids else "seen"

        # write one row at a time so the dashboard can read new results as they arrive
        pd.DataFrame([out_row]).to_csv(
            args.out,
            mode="a",
            header=write_header,
            index=False,
        )
        # flip to False after the first write so the header never gets repeated
        write_header = False

        # sleep to match the configured streaming speed
        time.sleep(delay)


if __name__ == "__main__":
    main()