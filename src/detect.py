import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest

USER_FEATURE_COLS = [
    "n_streams","uniq_tracks","uniq_ips","uniq_devices",
    "avg_completion","std_completion","repeat_ratio","tracks_per_ip"
]

def rule_score_users(user_daily: pd.DataFrame) -> pd.DataFrame:
    df = user_daily.copy()

    # Simple rules (interpretable)
    df["rule_flag"] = (
        (df["n_streams"] > 80) |
        (df["repeat_ratio"] > 0.85) |
        (df["tracks_per_ip"] > 60) |
        ((df["avg_completion"] > 0.97) & (df["uniq_tracks"] < 10))
    ).astype(int)

    # Rule score for ranking
    df["rule_score"] = (
        (df["n_streams"] / 80).clip(0, 3) +
        (df["repeat_ratio"] * 2) +
        (df["tracks_per_ip"] / 60).clip(0, 3) +
        (df["avg_completion"] > 0.97).astype(int)
    )
    return df

def iforest_score_users(user_daily: pd.DataFrame, seed=42) -> pd.DataFrame:
    df = user_daily.copy()
    X = df[USER_FEATURE_COLS].values

    model = IsolationForest(
        n_estimators=200,
        contamination=0.02,
        random_state=seed
    )
    model.fit(X)

    # higher = more anomalous (invert sign)
    df["iforest_score"] = -model.score_samples(X)
    df["iforest_flag"] = (df["iforest_score"] > np.quantile(df["iforest_score"], 0.98)).astype(int)
    return df

if __name__ == "__main__":
    user_daily = pd.read_parquet("data/processed/user_daily.parquet")

    scored = rule_score_users(user_daily)
    scored = iforest_score_users(scored)

    scored.to_parquet("data/processed/user_daily_scored.parquet", index=False)
    print("Wrote data/processed/user_daily_scored.parquet")
