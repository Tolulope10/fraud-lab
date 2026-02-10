import pandas as pd
import numpy as np

def build_daily_user_features(streams: pd.DataFrame) -> pd.DataFrame:
    df = streams.copy()
    df["date"] = pd.to_datetime(df["date"])

    # User-day features
    g = df.groupby(["date", "user_id"])
    feats = g.agg(
        n_streams=("track_id", "count"),
        uniq_tracks=("track_id", "nunique"),
        uniq_ips=("ip_cluster", "nunique"),
        uniq_devices=("device", "nunique"),
        avg_completion=("completion", "mean"),
        std_completion=("completion", "std")
    ).reset_index()

    feats["std_completion"] = feats["std_completion"].fillna(0.0)

    # suspicious ratios
    feats["repeat_ratio"] = 1 - (feats["uniq_tracks"] / feats["n_streams"]).clip(0, 1)
    feats["tracks_per_ip"] = feats["n_streams"] / feats["uniq_ips"].clip(lower=1)

    return feats

def build_daily_track_features(streams: pd.DataFrame) -> pd.DataFrame:
    df = streams.copy()
    df["date"] = pd.to_datetime(df["date"])
    g = df.groupby(["date", "track_id"])
    feats = g.agg(
        n_streams=("user_id", "count"),
        uniq_users=("user_id", "nunique"),
        uniq_ips=("ip_cluster", "nunique"),
        avg_completion=("completion", "mean")
    ).reset_index()

    feats["streams_per_user"] = feats["n_streams"] / feats["uniq_users"].clip(lower=1)
    feats["streams_per_ip"] = feats["n_streams"] / feats["uniq_ips"].clip(lower=1)
    return feats

if __name__ == "__main__":
    streams = pd.read_csv("data/raw/streams_with_fraud.csv", parse_dates=["ts"])
    user_feats = build_daily_user_features(streams)
    track_feats = build_daily_track_features(streams)

    user_feats.to_parquet("data/processed/user_daily.parquet", index=False)
    track_feats.to_parquet("data/processed/track_daily.parquet", index=False)
    print("Wrote data/processed/*.parquet")
