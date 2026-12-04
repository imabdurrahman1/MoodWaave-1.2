"""experiments/rev5_b_fma_full/02_evaluate_fma_leakage.py
Evaluates Default LightGBM on full fma_small (Lite-71 only) under:
(a) Random StratifiedKFold (5-fold x 3 repeats = 15 folds)
(b) Artist-disjoint StratifiedGroupKFold (5-fold x 3 repeats = 15 folds)
Saves fold assignments, per-fold metrics, artist overlap fraction under (a),
and summary CSV/JSON.
"""

import os
import json
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score
from lightgbm import LGBMClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))

META_CSV = os.path.join(HERE, "fma_small_metadata.csv")
FEATS_CSV = os.path.join(HERE, "fma_small_lite71_features.csv")
FAILED_CSV = os.path.join(HERE, "failed_tracks.csv")

FOLDS_OUT = os.path.join(HERE, "fma_full_leakage_folds.csv")
ASSIGNS_OUT = os.path.join(HERE, "fold_assignments.csv")
SUMMARY_CSV = os.path.join(HERE, "fma_full_leakage_summary.csv")
SUMMARY_JSON = os.path.join(HERE, "fma_full_leakage_summary.json")

FEATURE_GROUPS_JSON = os.path.join(PROJECT_ROOT, "experiments", "idea2_cost_pareto", "feature_groups.json")
with open(FEATURE_GROUPS_JSON, "r", encoding="utf-8") as f:
    _FG = json.load(f)["groups"]
LITE_FEATURES = _FG["MFCC"] + _FG["SpecContrast"] + _FG["Temporal"]

LGBM_PARAMS = {
    "n_estimators": 200,
    "learning_rate": 0.1,
    "num_leaves": 31,
    "min_child_samples": 20,
    "random_state": 42,
    "verbose": -1,
    "n_jobs": 1,
}


def main():
    t0 = time.perf_counter()
    print("=== TASK R5-B Step 3-4: Full fma_small Leakage Evaluation (Lite-71) ===")

    df_meta = pd.read_csv(META_CSV)
    df_feats = pd.read_csv(FEATS_CSV)
    df_fails = pd.read_csv(FAILED_CSV) if os.path.isfile(FAILED_CSV) else pd.DataFrame()

    df = pd.merge(df_meta, df_feats, on="track_id", how="inner").sort_values("track_id").reset_index(drop=True)
    n_usable = len(df)
    n_artists = int(df["artist_id"].nunique())
    tracks_per_artist = n_usable / float(n_artists)
    genre_counts = df["genre"].value_counts().sort_index().to_dict()

    print(f"Usable tracks: {n_usable} | Unique artists: {n_artists} | Tracks/artist: {tracks_per_artist:.4f}")
    print(f"Tracks per genre: {genre_counts}")

    X = df[LITE_FEATURES].values
    y_raw = df["genre"].values
    classes = sorted(np.unique(y_raw))
    c2i = {c: i for i, c in enumerate(classes)}
    y = np.array([c2i[g] for g in y_raw])
    groups = df["artist_id"].values
    tids = df["track_id"].values

    fold_records = []
    assign_records = []

    for proto_key, proto_name, splitter_cls in [
        ("random_stratified", "Random StratifiedKFold (5x3)", StratifiedKFold),
        ("artist_disjoint", "Artist-Disjoint StratifiedGroupKFold (5x3)", StratifiedGroupKFold),
    ]:
        print(f"\n--- Running {proto_name} ---")
        for repeat in range(3):
            seed = 42 + repeat * 100
            splitter = splitter_cls(n_splits=5, shuffle=True, random_state=seed)
            split_iter = splitter.split(X, y) if proto_key == "random_stratified" else splitter.split(X, y, groups)

            for fold_idx, (tr_idx, te_idx) in enumerate(split_iter):
                tr_artists = set(groups[tr_idx].tolist())
                te_artists_arr = groups[te_idx]
                overlap_frac = float(np.mean([a in tr_artists for a in te_artists_arr]))

                clf = LGBMClassifier(**LGBM_PARAMS)
                clf.fit(X[tr_idx], y[tr_idx])
                preds = clf.predict(X[te_idx])

                acc = float(accuracy_score(y[te_idx], preds))
                f1 = float(f1_score(y[te_idx], preds, average="macro"))

                fold_records.append({
                    "protocol": proto_key,
                    "protocol_name": proto_name,
                    "repeat": repeat,
                    "seed": seed,
                    "fold": fold_idx,
                    "n_train": int(len(tr_idx)),
                    "n_test": int(len(te_idx)),
                    "test_artist_overlap_frac": overlap_frac,
                    "accuracy": acc,
                    "macro_f1": f1,
                })

                # Record test fold assignment (each track appears in test once per repeat)
                for idx_val in te_idx:
                    assign_records.append({
                        "protocol": proto_key,
                        "repeat": repeat,
                        "fold": fold_idx,
                        "track_id": int(tids[idx_val]),
                        "artist_id": int(groups[idx_val]),
                        "genre": str(y_raw[idx_val]),
                    })

                print(f"  repeat={repeat} fold={fold_idx}: acc={acc*100:.2f}%, f1={f1:.4f}, overlap={overlap_frac*100:.2f}%")

                # Write incremental CSVs after every fold (Rule 3 / good practice)
                pd.DataFrame(fold_records).to_csv(FOLDS_OUT, index=False)

    df_folds = pd.DataFrame(fold_records)
    df_folds.to_csv(FOLDS_OUT, index=False)
    pd.DataFrame(assign_records).to_csv(ASSIGNS_OUT, index=False)

    r_sub = df_folds[df_folds["protocol"] == "random_stratified"]
    a_sub = df_folds[df_folds["protocol"] == "artist_disjoint"]

    r_acc_m = float(r_sub["accuracy"].mean()) * 100.0
    r_acc_sd = float(r_sub["accuracy"].std(ddof=1)) * 100.0
    a_acc_m = float(a_sub["accuracy"].mean()) * 100.0
    a_acc_sd = float(a_sub["accuracy"].std(ddof=1)) * 100.0
    diff_pp = r_acc_m - a_acc_m

    r_ov_m = float(r_sub["test_artist_overlap_frac"].mean()) * 100.0
    r_ov_sd = float(r_sub["test_artist_overlap_frac"].std(ddof=1)) * 100.0

    summary = {
        "dataset": "fma_small (full)",
        "features": "MOODWAAVE-Lite-71",
        "usable_tracks": n_usable,
        "failed_tracks": int(len(df_fails)),
        "tracks_per_genre": genre_counts,
        "unique_artists": n_artists,
        "tracks_per_artist": tracks_per_artist,
        "random_acc_mean_pct": r_acc_m,
        "random_acc_sd_pct": r_acc_sd,
        "artist_disjoint_acc_mean_pct": a_acc_m,
        "artist_disjoint_acc_sd_pct": a_acc_sd,
        "leakage_diff_pp": diff_pp,
        "random_test_artist_overlap_mean_pct": r_ov_m,
        "random_test_artist_overlap_sd_pct": r_ov_sd,
        "elapsed_sec": time.perf_counter() - t0,
    }

    pd.DataFrame([summary]).to_csv(SUMMARY_CSV, index=False)
    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== SUMMARY ===")
    print(f"Usable tracks: {n_usable} (failed: {len(df_fails)})")
    print(f"Unique artists: {n_artists} | Tracks/artist: {tracks_per_artist:.4f}")
    print(f"(a) Random StratifiedKFold (5x3): {r_acc_m:.2f}% ± {r_acc_sd:.2f}% | Artist overlap: {r_ov_m:.2f}% ± {r_ov_sd:.2f}%")
    print(f"(b) Artist-Disjoint StratifiedGroupKFold (5x3): {a_acc_m:.2f}% ± {a_acc_sd:.2f}%")
    print(f"Point difference (a) - (b): {diff_pp:+.2f} percentage points")


if __name__ == "__main__":
    main()
