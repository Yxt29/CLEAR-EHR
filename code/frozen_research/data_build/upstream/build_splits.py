"""Create patient-grouped development/validation/temporal-test manifests."""
import argparse, json, os
import numpy as np
import pandas as pd

OUT_DIR = "/root/autodl-tmp/mimic_processed"
SEED = 42

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--temporal-fraction", type=float, default=0.20)
    ap.add_argument("--validation-fraction", type=float, default=0.20)
    args = ap.parse_args()
    static = pd.read_csv(os.path.join(OUT_DIR, "static.csv"), parse_dates=["intime", "outtime"])
    static = static.dropna(subset=["subject_id", "stay_id", "intime"]).copy()
    static["subject_id"] = static["subject_id"].astype("int64")
    static["stay_id"] = static["stay_id"].astype("int64")
    static = static.sort_values("intime")
    subjects = static[["subject_id", "intime"]].drop_duplicates("subject_id")
    if args.test:
        subjects = subjects.iloc[: min(2000, len(subjects))].copy()
    n_test = max(1, int(len(subjects) * args.temporal_fraction))
    temporal = subjects.iloc[-n_test:]
    development = subjects.iloc[:-n_test]
    rng = np.random.RandomState(SEED)
    order = rng.permutation(len(development))
    n_val = max(1, int(len(development) * args.validation_fraction))
    val = development.iloc[order[:n_val]]
    train = development.iloc[order[n_val:]]
    out = os.path.join(OUT_DIR, "splits")
    os.makedirs(out, exist_ok=True)
    for name, frame in [("train", train), ("validation", val), ("temporal_test", temporal)]:
        ids = static[static.subject_id.isin(frame.subject_id)][["subject_id", "stay_id"]].drop_duplicates()
        ids.to_parquet(os.path.join(out, f"{name}_ids.parquet"), index=False)
    overlap = {}
    frames = {"train": train, "validation": val, "temporal_test": temporal}
    for a, x in frames.items():
        for b, y in frames.items():
            if a < b:
                overlap[f"{a}__{b}"] = int(len(set(x.subject_id) & set(y.subject_id)))
    summary = {"seed": SEED, "n_subjects": len(subjects), "overlap": overlap,
               "splits": {k: int(len(v)) for k, v in frames.items()},
               "time_ranges": {k: [v.intime.min().isoformat(), v.intime.max().isoformat()] for k, v in frames.items()}}
    with open(os.path.join(out, "split_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
