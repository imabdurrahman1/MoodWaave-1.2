"""experiments/rev5_c_colab/run_colab.py
Thin wrapper for TASK R5-C around experiments/rev2_final_timing/01_run_final_timing_benchmark.py
and common.py. Runs pipelines a, b, c ONLY:
  a) Original-113 with original Tonnetz (V0)
  b) Full-113 with Tonnetz V1
  c) MOODWAAVE-Lite-71

Strict measurement protocol preserved without modifying measurement code:
- Threads = 1 enforced before any numeric/ML imports (OMP, MKL, OPENBLAS, NUMBA, NUMEXPR, VECLIB, torch)
- Calls existing timing functions (run_warmup, benchmark_track_median -> time_pipeline_on_track)
- 1 warm-up track excluded per dataset before each pass
- Median of 3 repeats per track
- Run 1 (Forward order) and Run 2 (Reverse order)
- Incremental disk flush + fsync after EVERY track (disconnect-safe resume support)
- Automatic fallback refitting of default LightGBM models from bundled CSV feature tables
  if saved .pkl models cannot be unpickled or fail sanity predict() under Colab versions.
"""

import os
import sys

# Enforce single-threading BEFORE any numerical/ML library import
for _var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_var] = "1"

import gc
import json
import time
import platform
import argparse
import warnings
import importlib.util
import subprocess
import numpy as np
import pandas as pd
import joblib
import psutil
import torch
import librosa
import sklearn
import lightgbm
from lightgbm import LGBMClassifier, LGBMRegressor

warnings.filterwarnings("ignore")

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except Exception:
    pass

try:
    import numba
    numba.set_num_threads(1)
except Exception:
    pass

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.isdir(os.path.join(SCRIPT_DIR, "experiments", "rev2_final_timing")):
    PROJECT_ROOT = SCRIPT_DIR
    DEFAULT_OUT_DIR = os.path.join(SCRIPT_DIR, "results")
elif os.path.isdir(os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", "experiments", "rev2_final_timing"))):
    PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
    DEFAULT_OUT_DIR = os.path.join(SCRIPT_DIR, "local_test_results")
else:
    raise RuntimeError(f"Cannot locate experiments/rev2_final_timing relative to {SCRIPT_DIR}")

TIMING_DIR = os.path.join(PROJECT_ROOT, "experiments", "rev2_final_timing")
if TIMING_DIR not in sys.path:
    sys.path.insert(0, TIMING_DIR)

# Import unmodified baseline modules
import common as C  # noqa: E402

_bench_path = os.path.join(TIMING_DIR, "01_run_final_timing_benchmark.py")
_bench_spec = importlib.util.spec_from_file_location("rev2_final_timing_bench", _bench_path)
B = importlib.util.module_from_spec(_bench_spec)
_bench_spec.loader.exec_module(B)

# Three pipelines only (a, b, c) matching 01_run_final_timing_benchmark.py identifiers
PIPELINE_CONFIGS = [
    ("a_orig_113", "a) Original-113 with original Tonnetz"),
    ("b_full_113_v1", "b) Full-113 with Tonnetz V1"),
    ("c_lite_71", "c) MOODWAAVE-Lite-71"),
]
P_IDS = [p[0] for p in PIPELINE_CONFIGS]
P_NAME_MAP = dict(PIPELINE_CONFIGS)

CSV_COLUMNS = [
    "run",
    "dataset",
    "track_idx",
    "track_order_in_run",
    "track_path",
    "pipeline_id",
    "pipeline",
    "audio_load_ms",
    "feat_ms",
    "pred_ms",
    "total_ms",
]


def resolve_track_path(raw_path):
    """Prefer bundle-local PROJECT_ROOT/data/... path so isolated copies use bundled audio cleanly."""
    norm = raw_path.replace("\\", "/")
    idx = norm.find("/data/")
    if idx != -1:
        rel = norm[idx + 1 :]
        cand = os.path.join(PROJECT_ROOT, *rel.split("/"))
        if os.path.isfile(cand):
            return cand
    cand_direct = os.path.join(PROJECT_ROOT, *norm.split("/"))
    if os.path.isfile(cand_direct):
        return cand_direct
    if os.path.isfile(raw_path):
        return raw_path
    raise FileNotFoundError(f"Audio track not found: {raw_path} (root={PROJECT_ROOT})")


def _verify_model_predict(model, n_feats):
    """Ensure model is loaded, single-threaded, and can execute .predict() cleanly."""
    try:
        if hasattr(model, "set_params"):
            model.set_params(n_jobs=1)
    except Exception:
        pass
    x_dummy = np.zeros((1, n_feats), dtype=np.float64)
    _ = model.predict(x_dummy)


def refit_default_models():
    """Refit default LightGBM models for pipelines a, b, c from bundled feature tables."""
    t0 = time.perf_counter()
    df_gtz = pd.read_csv(C.GTZAN_CSV)
    df_gtz_v1 = pd.read_csv(C.GTZAN_TONNETZ_V1_CSV)
    gtz_merged = pd.merge(df_gtz, df_gtz_v1, on="filename", suffixes=("_orig", ""))

    y_gtz_str = df_gtz["label"].values
    classes_gtz = sorted(list(np.unique(y_gtz_str)))
    class_to_idx = {c: i for i, c in enumerate(classes_gtz)}
    y_gtz = np.array([class_to_idx[s] for s in y_gtz_str])

    df_pme = pd.read_csv(C.PMEMO_CSV)
    df_pme_v1 = pd.read_csv(C.PMEMO_TONNETZ_V1_CSV)
    df_pme["musicId_str"] = df_pme["musicId"].astype(str)
    df_pme_v1["musicId_str"] = df_pme_v1["musicId"].astype(str)
    pme_merged = pd.merge(df_pme, df_pme_v1, on="musicId_str", suffixes=("_orig", ""))

    y_pme_v = df_pme["Valence(mean)"].values
    y_pme_a = df_pme["Arousal(mean)"].values

    # Pipeline a: Original-113
    X_gtz_orig = df_gtz[C.FULL_FEATURES_ORIG].values
    X_pme_orig = df_pme[C.FULL_FEATURES_ORIG].values
    m_a = (
        LGBMClassifier(**C.LGBM_GENRE_PARAMS).fit(X_gtz_orig, y_gtz),
        LGBMRegressor(**C.LGBM_MOOD_PARAMS).fit(X_pme_orig, y_pme_v),
        LGBMRegressor(**C.LGBM_MOOD_PARAMS).fit(X_pme_orig, y_pme_a),
    )

    # Pipeline b: Full-113 + Tonnetz V1
    X_gtz_v1 = gtz_merged[C.FULL_FEATURES_ORIG].values
    X_pme_v1 = pme_merged[C.FULL_FEATURES_ORIG].values
    m_b = (
        LGBMClassifier(**C.LGBM_GENRE_PARAMS).fit(X_gtz_v1, y_gtz),
        LGBMRegressor(**C.LGBM_MOOD_PARAMS).fit(X_pme_v1, y_pme_v),
        LGBMRegressor(**C.LGBM_MOOD_PARAMS).fit(X_pme_v1, y_pme_a),
    )

    # Pipeline c: MOODWAAVE-Lite-71
    X_gtz_lite = df_gtz[C.LITE_FEATURES].values
    X_pme_lite = df_pme[C.LITE_FEATURES].values
    m_c = (
        LGBMClassifier(**C.LGBM_GENRE_PARAMS).fit(X_gtz_lite, y_gtz),
        LGBMRegressor(**C.LGBM_MOOD_PARAMS).fit(X_pme_lite, y_pme_v),
        LGBMRegressor(**C.LGBM_MOOD_PARAMS).fit(X_pme_lite, y_pme_a),
    )

    elapsed = time.perf_counter() - t0
    print(f"Refitted all 9 default LightGBM models (pipelines a, b, c) in {elapsed:.2f}s.", flush=True)
    return {"a": m_a, "b": m_b, "c": m_c}, elapsed


def load_or_refit_models(force_refit=False):
    """Try loading bundled .pkl models and running sanity predict(); fallback to refitting if needed."""
    models_dir = os.path.join(C.BASE_DIR, "models")
    spec = {
        "a": (
            [
                "pipe_a_genre_orig113.pkl",
                "pipe_a_val_orig113.pkl",
                "pipe_a_aro_orig113.pkl",
            ],
            113,
        ),
        "b": (
            [
                "pipe_b_genre_full113_v1.pkl",
                "pipe_b_val_full113_v1.pkl",
                "pipe_b_aro_full113_v1.pkl",
            ],
            113,
        ),
        "c": (
            [
                "pipe_c_genre_lite71.pkl",
                "pipe_c_val_lite71.pkl",
                "pipe_c_aro_lite71.pkl",
            ],
            71,
        ),
    }

    if not force_refit:
        try:
            loaded = {}
            for k, (fnames, n_feats) in spec.items():
                tup = []
                for fn in fnames:
                    fp = os.path.join(models_dir, fn)
                    m = joblib.load(fp)
                    _verify_model_predict(m, n_feats)
                    tup.append(m)
                loaded[k] = tuple(tup)
            info = {
                "model_source": "unpickled_saved_models",
                "reason": None,
                "scikit_learn": sklearn.__version__,
                "lightgbm": lightgbm.__version__,
            }
            print("Successfully loaded and verified all 9 serialized models (pipelines a, b, c).", flush=True)
            return loaded, info
        except Exception as e:
            reason = f"{type(e).__name__}: {e}"
            print(f"[NOTICE] Saved models could not be unpickled/executed ({reason}).", flush=True)
            print("[NOTICE] Refitting the same default LightGBM models from bundled feature tables...", flush=True)
    else:
        reason = "forced_by_cli_flag"
        print("[NOTICE] --force-refit requested; refitting default LightGBM models from feature tables...", flush=True)

    refitted, refit_sec = refit_default_models()
    for k, (_, n_feats) in spec.items():
        for m in refitted[k]:
            _verify_model_predict(m, n_feats)
    info = {
        "model_source": "refitted_from_feature_tables",
        "reason": reason,
        "refit_seconds": round(refit_sec, 3),
        "scikit_learn": sklearn.__version__,
        "lightgbm": lightgbm.__version__,
    }
    return refitted, info


def collect_environment(out_dir, model_info, num_tracks):
    """Log runtime environment, thread enforcement, and library versions to results/environment.json."""
    os.makedirs(out_dir, exist_ok=True)
    cpu_model = platform.processor()
    try:
        if platform.system() == "Linux":
            out = subprocess.check_output(["lscpu"], text=True)
            for line in out.splitlines():
                if "Model name:" in line:
                    cpu_model = line.split(":", 1)[1].strip()
                    break
        elif platform.system() == "Windows":
            res = subprocess.run(
                ["powershell", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                capture_output=True,
                text=True,
            )
            if res.returncode == 0 and res.stdout.strip():
                cpu_model = res.stdout.strip()
    except Exception:
        pass

    import importlib.metadata as md
    import scipy
    import soundfile
    import audioread

    def _pkg_ver(pip_name, mod):
        v = getattr(mod, "__version__", None)
        if v:
            return str(v)
        try:
            return md.version(pip_name)
        except Exception:
            return "installed"

    numba_ver = None
    numba_threads = None
    try:
        import numba
        numba_ver = _pkg_ver("numba", numba)
        numba_threads = numba.get_num_threads()
    except Exception:
        pass

    env = {
        "project": "MOODWAAVE",
        "task": "TASK R5-C Colab Benchmark",
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "machine": platform.machine(),
        "cpu_model": cpu_model,
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "python_version": sys.version,
        "num_tracks_requested": num_tracks,
        "repeats_per_track": B.REPEATS,
        "pipelines": P_IDS,
        "thread_settings": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "NUMBA_NUM_THREADS": os.environ.get("NUMBA_NUM_THREADS"),
            "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS"),
            "torch_threads": torch.get_num_threads(),
            "numba_threads": numba_threads,
        },
        "libraries": {
            "numpy": _pkg_ver("numpy", np),
            "scipy": _pkg_ver("scipy", scipy),
            "librosa": _pkg_ver("librosa", librosa),
            "numba": numba_ver,
            "pandas": _pkg_ver("pandas", pd),
            "scikit-learn": _pkg_ver("scikit-learn", sklearn),
            "lightgbm": _pkg_ver("lightgbm", lightgbm),
            "soundfile": _pkg_ver("soundfile", soundfile),
            "audioread": _pkg_ver("audioread", audioread),
            "joblib": _pkg_ver("joblib", joblib),
            "psutil": _pkg_ver("psutil", psutil),
            "torch": _pkg_ver("torch", torch),
        },
        "model_loading": model_info,
    }
    env_path = os.path.join(out_dir, "environment.json")
    with open(env_path, "w", encoding="utf-8") as f:
        json.dump(env, f, indent=2)
    return env


def load_completed_tracks(csv_path):
    """Load completed (dataset, track_idx) pairs (requiring all 3 pipelines) and clean partial rows."""
    if not os.path.isfile(csv_path) or os.path.getsize(csv_path) == 0:
        return set(), []
    df = pd.read_csv(csv_path)
    if df.empty:
        return set(), []
    expected_set = set(P_IDS)
    done_pairs = set()
    keep_mask = np.zeros(len(df), dtype=bool)
    for (ds, tidx), grp in df.groupby(["dataset", "track_idx"], sort=False):
        if expected_set.issubset(set(grp["pipeline_id"].tolist())):
            done_pairs.add((str(ds), int(tidx)))
            keep_mask[grp.index] = True
    if not keep_mask.all():
        df_clean = df[keep_mask].copy()
        df_clean.to_csv(csv_path, index=False)
        print(f"  [Resume] Cleaned incomplete partial track rows; preserved {len(done_pairs)} complete tracks.", flush=True)
    return done_pairs, df[keep_mask].to_dict("records")


def append_track_rows(csv_path, rows):
    """Append one track's 3 pipeline rows cleanly and fsync immediately."""
    need_header = (not os.path.isfile(csv_path)) or os.path.getsize(csv_path) == 0
    df_chunk = pd.DataFrame(rows, columns=CSV_COLUMNS)
    csv_text = df_chunk.to_csv(header=need_header, index=False, lineterminator="\n")
    with open(csv_path, "a", encoding="utf-8", newline="") as f:
        f.write(csv_text)
        f.flush()
        os.fsync(f.fileno())


def run_single_pass(run_name, reverse_flag, datasets, models, out_csv):
    """Execute one complete pass (Run_1_Forward or Run_2_Reverse) with resume & per-track flush."""
    t_run_start = time.time()
    print("\n" + "=" * 72, flush=True)
    print(f"STARTING {run_name} (Reverse Order = {reverse_flag})", flush=True)
    print(f"Output CSV (flushed after every track): {out_csv}", flush=True)
    print("=" * 72, flush=True)

    done_pairs, _ = load_completed_tracks(out_csv)
    if done_pairs:
        print(f"[Resume] Found {len(done_pairs)} already-completed dataset-tracks in {out_csv}.", flush=True)

    for ds_name, tracks, warmup_track in datasets:
        n_total = len(tracks)
        # Check if dataset already completely done in this CSV
        pending_check = [
            idx for idx in range(n_total) if (ds_name, idx) not in done_pairs
        ]
        if not pending_check:
            print(f"\n--- [{run_name}] {ds_name}: All {n_total} tracks already completed. Skipping. ---", flush=True)
            continue

        print(f"\n--- [{run_name}] Timing {ds_name} ({n_total} tracks; remaining={len(pending_check)}) ---", flush=True)
        # Always execute 1 warm-up track (excluded from stats) before starting/resuming a dataset pass
        B.run_warmup(warmup_track, models, P_IDS)

        current_tracks = list(reversed(tracks)) if reverse_flag else list(tracks)
        ds_start = time.time()
        tracks_done_now = 0

        for t_idx, track_path in enumerate(current_tracks):
            orig_track_idx = (n_total - 1 - t_idx) if reverse_flag else t_idx
            if (ds_name, orig_track_idx) in done_pairs:
                continue

            gc.collect()
            track_rows = []
            lat_str_parts = []
            for p_id, p_name in PIPELINE_CONFIGS:
                l_ms, f_ms, p_ms, tot_ms = B.benchmark_track_median(
                    track_path, p_id, models, repeats=B.REPEATS
                )
                try:
                    disp_path = os.path.relpath(track_path, PROJECT_ROOT).replace("\\", "/")
                except ValueError:
                    disp_path = track_path
                track_rows.append(
                    {
                        "run": run_name,
                        "dataset": ds_name,
                        "track_idx": orig_track_idx,
                        "track_order_in_run": t_idx,
                        "track_path": disp_path,
                        "pipeline_id": p_id,
                        "pipeline": p_name,
                        "audio_load_ms": l_ms,
                        "feat_ms": f_ms,
                        "pred_ms": p_ms,
                        "total_ms": tot_ms,
                    }
                )
                lat_str_parts.append(f"{p_id[0]}={tot_ms:.1f}ms")

            append_track_rows(out_csv, track_rows)
            done_pairs.add((ds_name, orig_track_idx))
            tracks_done_now += 1

            elapsed_ds = time.time() - ds_start
            rate = tracks_done_now / elapsed_ds if elapsed_ds > 0 else 0.0
            rem = sum(1 for i in range(n_total) if (ds_name, i) not in done_pairs)
            eta = rem / rate if rate > 0 else 0.0
            print(
                f"  [{run_name} | {ds_name} idx={orig_track_idx:02d} ({t_idx+1}/{n_total})] "
                + " ".join(lat_str_parts)
                + f" | elapsed={elapsed_ds:.1f}s | ETA={eta/60.0:.1f}m",
                flush=True,
            )

    print(f"\nCompleted {run_name} in {(time.time() - t_run_start)/60.0:.2f} minutes.", flush=True)


def compile_colab_summary(out_dir, run1_csv, run2_csv):
    """If both Run 1 and Run 2 CSVs exist, compile pooled summary tables in out_dir."""
    if not (os.path.isfile(run1_csv) and os.path.isfile(run2_csv)):
        return
    df1 = pd.read_csv(run1_csv)
    df2 = pd.read_csv(run2_csv)
    if df1.empty or df2.empty:
        return

    df_all = pd.concat([df1, df2], ignore_index=True)
    df_all.to_csv(os.path.join(out_dir, "colab_timing_raw_all_runs.csv"), index=False)

    # Run 1 vs Run 2 comparison
    comp_rows = []
    for (ds, pid, pname), g in df_all.groupby(["dataset", "pipeline_id", "pipeline"]):
        g1 = g[g["run"] == "Run_1_Forward"]["total_ms"]
        g2 = g[g["run"] == "Run_2_Reverse"]["total_ms"]
        m1 = float(g1.mean()) if len(g1) else np.nan
        m2 = float(g2.mean()) if len(g2) else np.nan
        diff_ms = m2 - m1
        diff_pct = (diff_ms / m1) * 100.0 if m1 and not np.isnan(m1) else np.nan
        comp_rows.append(
            {
                "dataset": ds,
                "pipeline_id": pid,
                "pipeline": pname,
                "run1_mean_ms": m1,
                "run1_std_ms": float(g1.std(ddof=1)) if len(g1) > 1 else np.nan,
                "run2_mean_ms": m2,
                "run2_std_ms": float(g2.std(ddof=1)) if len(g2) > 1 else np.nan,
                "diff_ms (run2 - run1)": diff_ms,
                "diff_pct": diff_pct,
            }
        )
    pd.DataFrame(comp_rows).to_csv(os.path.join(out_dir, "colab_timing_runs_comparison.csv"), index=False)

    # Pooled per-track mean across Run 1 and Run 2 (matching 01_run_final_timing_benchmark.py)
    df_pt = (
        df_all.groupby(["dataset", "track_idx", "pipeline_id", "pipeline"])
        .agg(
            audio_load_ms=("audio_load_ms", "mean"),
            feat_ms=("feat_ms", "mean"),
            pred_ms=("pred_ms", "mean"),
            total_ms=("total_ms", "mean"),
        )
        .reset_index()
    )
    df_pt.to_csv(os.path.join(out_dir, "colab_timing_per_track.csv"), index=False)

    summary_rows = []
    for ds_name in ["GTZAN", "PMEmo", "Overall"]:
        sub = df_pt if ds_name == "Overall" else df_pt[df_pt["dataset"] == ds_name]
        if sub.empty:
            continue
        orig_mean = float(sub[sub["pipeline_id"] == "a_orig_113"]["total_ms"].mean())
        v1_mean = float(sub[sub["pipeline_id"] == "b_full_113_v1"]["total_ms"].mean())
        tonnetz_share_pct = ((orig_mean - v1_mean) / orig_mean) * 100.0 if orig_mean > 0 else np.nan
        for p_id, p_name in PIPELINE_CONFIGS:
            pr = sub[sub["pipeline_id"] == p_id]
            tot_m = float(pr["total_ms"].mean())
            summary_rows.append(
                {
                    "dataset": ds_name,
                    "pipeline_id": p_id,
                    "pipeline": p_name,
                    "n_tracks": int(len(pr)),
                    "audio_load_ms_mean": float(pr["audio_load_ms"].mean()),
                    "audio_load_ms_sd": float(pr["audio_load_ms"].std(ddof=1)) if len(pr) > 1 else 0.0,
                    "feat_ms_mean": float(pr["feat_ms"].mean()),
                    "feat_ms_sd": float(pr["feat_ms"].std(ddof=1)) if len(pr) > 1 else 0.0,
                    "pred_ms_mean": float(pr["pred_ms"].mean()),
                    "pred_ms_sd": float(pr["pred_ms"].std(ddof=1)) if len(pr) > 1 else 0.0,
                    "total_ms_mean": tot_m,
                    "total_ms_sd": float(pr["total_ms"].std(ddof=1)) if len(pr) > 1 else 0.0,
                    "rtf": (tot_m / 1000.0) / 30.0,
                    "speedup_vs_orig": orig_mean / tot_m if tot_m > 0 else np.nan,
                    "tonnetz_share_pct": tonnetz_share_pct if p_id == "a_orig_113" else np.nan,
                }
            )
    pd.DataFrame(summary_rows).to_csv(os.path.join(out_dir, "colab_timing_table.csv"), index=False)
    print(f"\nCompiled pooled Colab summary tables in {out_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="MOODWAAVE TASK R5-C Colab CPU Timing Wrapper")
    parser.add_argument(
        "--run",
        choices=["forward", "reverse", "both"],
        default="both",
        help="Which pass to run: forward (Run 1), reverse (Run 2), or both.",
    )
    parser.add_argument(
        "--num-tracks",
        type=int,
        default=100,
        help="Tracks per dataset (default: 100; use 3 for smoke test).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=DEFAULT_OUT_DIR,
        help="Output directory for CSVs and logs.",
    )
    parser.add_argument(
        "--force-refit",
        action="store_true",
        help="Force refitting default LightGBM models from feature tables instead of unpickling .pkl files.",
    )
    args = parser.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 72, flush=True)
    print("MOODWAAVE — TASK R5-C Benchmark Wrapper (Pipelines a, b, c only)", flush=True)
    print("=" * 72, flush=True)

    models, model_info = load_or_refit_models(force_refit=args.force_refit)
    env = collect_environment(out_dir, model_info, args.num_tracks)
    print(f"CPU: {env['cpu_model']} | OS: {env['os']} | RAM: {env['ram_gb']} GB", flush=True)
    print(f"Thread settings: {env['thread_settings']}", flush=True)
    print(f"Model source: {model_info['model_source']}", flush=True)

    with open(C.SAMPLE_IDS_JSON, "r", encoding="utf-8") as f:
        samples = json.load(f)
    gtzan_tracks = [resolve_track_path(p) for p in samples["GTZAN"][: args.num_tracks]]
    pmemo_tracks = [resolve_track_path(p) for p in samples["PMEmo"][: args.num_tracks]]

    warmup_gtzan = os.path.join(PROJECT_ROOT, "data", "gtzan", "genres_original", "blues", "blues.00000.wav")
    warmup_pmemo = os.path.join(PROJECT_ROOT, "data", "pmemo", "chorus", "1.mp3")
    assert os.path.isfile(warmup_gtzan), f"Missing warmup track {warmup_gtzan}"
    assert os.path.isfile(warmup_pmemo), f"Missing warmup track {warmup_pmemo}"

    print(f"Loaded {len(gtzan_tracks)} GTZAN WAV + {len(pmemo_tracks)} PMEmo MP3 tracks.", flush=True)

    datasets = [
        ("GTZAN", gtzan_tracks, warmup_gtzan),
        ("PMEmo", pmemo_tracks, warmup_pmemo),
    ]

    run1_csv = os.path.join(out_dir, "colab_timing_run1_forward.csv")
    run2_csv = os.path.join(out_dir, "colab_timing_run2_reverse.csv")

    if args.run in ("forward", "both"):
        run_single_pass("Run_1_Forward", False, datasets, models, run1_csv)

    if args.run in ("reverse", "both"):
        run_single_pass("Run_2_Reverse", True, datasets, models, run2_csv)

    compile_colab_summary(out_dir, run1_csv, run2_csv)
    print("\nDone cleanly.", flush=True)


if __name__ == "__main__":
    main()
