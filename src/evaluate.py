import pandas as pd
import matplotlib.pyplot as plt

def evaluate_over_time(scored, fraud_users):
    df = scored.merge(fraud_users, on="user_id", how="left")
    df["is_fraud_user"] = df["is_fraud_user"].fillna(0).astype(int)

    # Choose one flag to evaluate (or combine)
    df["flag"] = ((df["rule_flag"] == 1) | (df["iforest_flag"] == 1)).astype(int)

    daily = []
    for d, g in df.groupby("date"):
        tp = ((g["flag"] == 1) & (g["is_fraud_user"] == 1)).sum()
        fp = ((g["flag"] == 1) & (g["is_fraud_user"] == 0)).sum()
        fn = ((g["flag"] == 0) & (g["is_fraud_user"] == 1)).sum()

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        daily.append((pd.to_datetime(d), tp, fp, fn, precision, recall))

    daily = pd.DataFrame(daily, columns=["date","tp","fp","fn","precision","recall"]).sort_values("date")
    return daily

if __name__ == "__main__":
    scored = pd.read_parquet("data/processed/user_daily_scored.parquet")
    fraud_users = pd.read_csv("data/raw/fraud_users.csv")

    daily = evaluate_over_time(scored, fraud_users)
    daily.to_csv("outputs/daily_metrics.csv", index=False)

    plt.figure()
    plt.plot(daily["date"], daily["precision"], label="precision")
    plt.plot(daily["date"], daily["recall"], label="recall")
    plt.legend()
    plt.title("Detection quality over time (fraud adapts → drift)")
    plt.xlabel("date")
    plt.ylabel("score")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("outputs/figures/precision_recall_over_time.png", dpi=160)
    print("Wrote outputs/daily_metrics.csv and outputs/figures/precision_recall_over_time.png")
