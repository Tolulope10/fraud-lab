import numpy as np
import pandas as pd

def inject_fraud(streams, users, tracks, seed=13):
    rng = np.random.default_rng(seed)

    streams = streams.copy()
    streams["is_fraud_event"] = 0
    streams["fraud_type"] = None

    # Choose target tracks to boost (streaming ring)
    target_tracks = rng.choice(tracks["track_id"].values, size=25, replace=False)

    # Choose fraud users
    user_ids = users["user_id"].values
    farm_users = rng.choice(user_ids, size=350, replace=False)
    ring_users = rng.choice(list(set(user_ids) - set(farm_users)), size=250, replace=False)
    slow_users = rng.choice(list(set(user_ids) - set(farm_users) - set(ring_users)), size=200, replace=False)

    # Pick a few shared IP clusters for farms/rings
    farm_ip = int(rng.integers(0, 100))     # tight cluster
    ring_ip = int(rng.integers(100, 200))   # another tight cluster

    min_day = pd.to_datetime(streams["date"]).min()
    max_day = pd.to_datetime(streams["date"]).max()
    all_days = pd.date_range(min_day, max_day, freq="D")

    fraud_events = []

    for i, day in enumerate(all_days):
        # Adaptation: early days are obvious, later days become stealthier
        # i grows over time; reduce volume + spread device later
        adapt = i / max(1, (len(all_days)-1))

        # --- 1) Account farm bursts (mostly early, then rate-limited) ---
        if rng.random() < (0.7 - 0.4*adapt):
            k_users = int(120 * (1 - 0.6*adapt))
            chosen_users = rng.choice(farm_users, size=max(10, k_users), replace=False)

            for uid in chosen_users:
                k = int(rng.integers(40, 120) * (1 - 0.7*adapt) + 5)  # volume declines over time
                secs = rng.integers(0, 6*3600, size=k)  # tight time window
                ts = day + pd.to_timedelta(secs, unit="s")
                tr = rng.choice(target_tracks, size=k, replace=True)

                dev = rng.choice(["android","web"], size=k, p=[0.7,0.3])
                completion = np.clip(rng.normal(0.98, 0.04, size=k), 0.4, 1.0)

                fraud_events.append(pd.DataFrame({
                    "ts": ts,
                    "date": pd.to_datetime(ts).date,
                    "user_id": uid,
                    "track_id": tr,
                    "completion": completion,
                    "device": dev,
                    "ip_cluster": farm_ip,
                    "is_fraud_event": 1,
                    "fraud_type": "account_farm"
                }))

        # --- 2) Streaming ring (consistent, coordinated, adapts to spread over time) ---
        ring_size = int(180 - 80*adapt)
        chosen_ring_users = rng.choice(ring_users, size=max(30, ring_size), replace=False)
        ring_tracks = rng.choice(target_tracks, size=8, replace=False)

        for uid in chosen_ring_users:
            base_k = rng.integers(25, 60)
            k = int(base_k * (1 - 0.3*adapt))
            secs = rng.integers(18*3600, 23*3600, size=k)  # evening concentration
            ts = day + pd.to_timedelta(secs, unit="s")
            tr = rng.choice(ring_tracks, size=k, replace=True)

            # adaptation: device diversity increases over time
            if adapt < 0.5:
                dev = rng.choice(["desktop","web"], size=k, p=[0.8,0.2])
                ip = ring_ip
            else:
                dev = rng.choice(["desktop","web","android","ios"], size=k, p=[0.35,0.25,0.25,0.15])
                ip = int(rng.integers(100, 350))  # spread IP clusters

            completion = np.clip(rng.normal(0.97, 0.05, size=k), 0.2, 1.0)

            fraud_events.append(pd.DataFrame({
                "ts": ts,
                "date": pd.to_datetime(ts).date,
                "user_id": uid,
                "track_id": tr,
                "completion": completion,
                "device": dev,
                "ip_cluster": ip,
                "is_fraud_event": 1,
                "fraud_type": "streaming_ring"
            }))

        # --- 3) Slow-burn mimic (low-volume, human-ish, harder to detect later) ---
        chosen_slow_users = rng.choice(slow_users, size=90, replace=False)
        for uid in chosen_slow_users:
            k = int(rng.integers(6, 18) * (1 + 0.2*adapt))  # slightly increases
            secs = rng.integers(8*3600, 23*3600, size=k)
            ts = day + pd.to_timedelta(secs, unit="s")
            # mix targets + popular organic tracks to hide
            tr = rng.choice(
                np.concatenate([target_tracks, tracks.sample(400, random_state=1)["track_id"].values]),
                size=k,
                replace=True
            )
            dev = rng.choice(["ios","android","web","desktop"], size=k, p=[0.25,0.35,0.2,0.2])
            ip = int(rng.integers(0, 6000))
            completion = np.clip(rng.normal(0.86, 0.22, size=k), 0.05, 1.0)

            fraud_events.append(pd.DataFrame({
                "ts": ts,
                "date": pd.to_datetime(ts).date,
                "user_id": uid,
                "track_id": tr,
                "completion": completion,
                "device": dev,
                "ip_cluster": ip,
                "is_fraud_event": 1,
                "fraud_type": "slow_burn"
            }))

    fraud_df = pd.concat(fraud_events, ignore_index=True)
    combined = pd.concat([streams, fraud_df], ignore_index=True).sort_values("ts")

    # User-level weak labels (for evaluation only)
    fraud_users = pd.DataFrame({
        "user_id": np.unique(np.concatenate([farm_users, ring_users, slow_users])),
    })
    fraud_users["is_fraud_user"] = 1

    return combined, fraud_users

if __name__ == "__main__":
    streams = pd.read_csv("data/raw/streams_base.csv", parse_dates=["ts"])
    users = pd.read_csv("data/raw/users.csv")
    tracks = pd.read_csv("data/raw/tracks.csv")

    combined, fraud_users = inject_fraud(streams, users, tracks)
    combined.to_csv("data/raw/streams_with_fraud.csv", index=False)
    fraud_users.to_csv("data/raw/fraud_users.csv", index=False)

    print("Wrote data/raw/streams_with_fraud.csv and data/raw/fraud_users.csv")
