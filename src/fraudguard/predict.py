import joblib
import pandas as pd

# I keep model loading in its own function so every other module, (the streamer, any future API layer, etc.) imports from one place
# If I ever switch from joblib to ONNX or pickle, I only change it here
def load_model(path: str):
    return joblib.load(path)

# Takes the trained pipeline and a feature DataFrame and returns the same
# DataFrame with an extra column showing the model's fraud probability for each row
# I copy the input so the caller's original DataFrame is never modified in place that kind of silent mutation is hard to debug downstream
def score_dataframe(model, df: pd.DataFrame) -> pd.DataFrame:
    # predict_proba returns [[prob_legit, prob_fraud], ...] for each row;
    # I only need the fraud column (index 1)
    probs = model.predict_proba(df)[:, 1]
    out = df.copy()
    out["fraud_probability"] = probs
    return out