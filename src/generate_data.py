import numpy as np
import pandas as pd

def make_users(n_users=20000, seed=7):
    rng = np.random.default_rng(seed)
    users = pd.DataFrame({
        "user_id": [f"u_{i:05d}" for i in range(n_users)],
        "home_region": rng.choice(["UK", "SE", "DE", "US", "BR"], size=n_users, p=[0.25,0.15,0.2,0.25,0.15]),
        "plan": rng.choice(["free", "premium"], size=n_users, p=[0.7, 0.3]),
        "is_new": rng.choice([0,1], size=n_users, p=[0.8,0.2])
    })
    return users

def make_catalog(n_tracks=5000, seed=7):
    rng = np.random.default_rng(seed)
    tracks = pd.DataFrame({
        "track_id": [f"t_{i:05d}" for i in range(n_tracks)],
        "artist_id": [f"a_{x:04d}" for x in rng.integers(0, 1200, size=n_tracks)],
        "genre": rng.choice(["pop","hiphop","afrobeats","rock","edm","podcast"], size=n_tracks),
        # popularity drives organic plays
        "popularity": rng.beta(2, 6, size=n_tracks)
    })
    return tracks

def simulate_streams(users, tracks, start="2026-01-01", n_days=21, seed=7):
    rng = np.random.default_rng(seed)
    start_ts = pd.Timestamp(start)

    # user activity intensity (long tail)
    base_activity = rng.lognormal(mean=0.0, sigma=1.0, size=len(users))
    base_activity = base_activity / base_activity.mean()

    events = []
    for d in range(n_days):
        day = start_ts + pd.Timedelta(days=d)

        # daily active users
        dau_prob = np.clip(0.12 * base_activity, 0, 0.9)
        active = rng.random(len(users)) < dau_prob
        active_users = users.loc[active, "user_id"].values

        # streams per active user
        lam = 12 * base_activity[active]
        n_streams = rng.poisson(lam=lam)

        # sample tracks proportional to popularity
        track_probs = tracks["popularity"].values
        track_probs = track_probs / track_probs.sum()

        # simulate events
        for uid, k in zip(active_users, n_streams):
            if k == 0:
                continue
            # session times within the day
            secs = rng.integers(0, 24*3600, size=k)
            ts = day + pd.to_timedelta(secs, unit="s")

            chosen = rng.choice(tracks["track_id"].values, size=k, p=track_probs)

            # completion ratio (podcasts often longer)
            completion = np.clip(rng.normal(0.85, 0.2, size=k), 0.05, 1.0)

            # device + ip (rough)
            device = rng.choice(["ios","android","web","desktop"], size=k, p=[0.3,0.35,0.2,0.15])
            ip_cluster = rng.integers(0, 6000)  # coarse cluster id

            events.append(pd.DataFrame({
                "ts": ts,
                "date": pd.to_datetime(ts).date,
                "user_id": uid,
                "track_id": chosen,
                "completion": completion,
                "device": device,
                "ip_cluster": ip_cluster
            }))

    streams = pd.concat(events, ignore_index=True)
    streams.sort_values("ts", inplace=True)
    return streams

if __name__ == "__main__":
    users = make_users()
    tracks = make_catalog()
    streams = simulate_streams(users, tracks)

    streams.to_csv("data/raw/streams_base.csv", index=False)
    users.to_csv("data/raw/users.csv", index=False)
    tracks.to_csv("data/raw/tracks.csv", index=False)

    print("Wrote data/raw/streams_base.csv")
