"""experiments/rev5_b_fma_full/01_extract_fma_full_lite71.py
Extracts MOODWAAVE Lite-71 features (MFCC 52 + SpecContrast 14 + Temporal 5)
for the full fma_small dataset (8,000 tracks) under standard settings:
sr=22050, mono, first 30 s, shared STFT. Does NOT compute Tonnetz or chroma.
Downloads remaining tracks via RemoteZip range requests with connection pooling.
"""

import os
import sys
import time
import json
import threading
import concurrent.futures
import io
import numpy as np
import pandas as pd
import requests
from remotezip import RemoteZip

# Enforce 1 thread per math library so multi-worker pool uses CPU cores cleanly
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import librosa

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
FMA_TRACKS_CSV = os.path.join(PROJECT_ROOT, "data", "fma", "fma_metadata", "tracks.csv")
FMA_AUDIO_DIR = os.path.join(PROJECT_ROOT, "data", "fma", "audio")
FMA_ZIP_URL = "https://os.unil.cloud.switch.ch/fma/fma_small.zip"

META_OUT = os.path.join(HERE, "fma_small_metadata.csv")
FEATS_OUT = os.path.join(HERE, "fma_small_lite71_features.csv")
FAILED_OUT = os.path.join(HERE, "failed_tracks.csv")

FEATURE_GROUPS_JSON = os.path.join(PROJECT_ROOT, "experiments", "idea2_cost_pareto", "feature_groups.json")
with open(FEATURE_GROUPS_JSON, "r", encoding="utf-8") as f:
    _FG = json.load(f)["groups"]
LITE_FEATURES = _FG["MFCC"] + _FG["SpecContrast"] + _FG["Temporal"]  # 71 features

thread_local = threading.local()


def get_remote_zip():
    if not hasattr(thread_local, "zip"):
        s = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=4, max_retries=3)
        s.mount("https://", adapter)
        thread_local.zip = RemoteZip(FMA_ZIP_URL, session=s)
    return thread_local.zip


def _ms(prefix, M):
    d = {}
    for i in range(M.shape[0]):
        d[f"{prefix}_mean_{i+1}"] = float(np.mean(M[i]))
        d[f"{prefix}_std_{i+1}"] = float(np.std(M[i]))
    return d


def _stats(name, M):
    return {f"{name}_mean": float(np.mean(M)), f"{name}_std": float(np.std(M))}


def extract_lite_71(y, sr):
    """Exact shared-STFT MOODWAAVE-Lite-71 extractor (no Tonnetz, no chroma)."""
    S = np.abs(librosa.stft(y))
    feats = {}
    # MFCC + deltas (52)
    mel = librosa.feature.melspectrogram(S=S**2, sr=sr)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=13)
    feats.update(_ms("mfcc", mfcc))
    feats.update(_ms("delta_mfcc", librosa.feature.delta(mfcc)))
    # Spectral contrast (14)
    feats.update(_ms("spectral_contrast", librosa.feature.spectral_contrast(S=S, sr=sr)))
    # Temporal (5)
    feats.update(_stats("zcr", librosa.feature.zero_crossing_rate(y)))
    feats.update(_stats("rms", librosa.feature.rms(y=y)))
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    feats["tempo"] = float(np.asarray(tempo).item())
    return feats


def process_local_track(args):
    """Extract features from an audio file already on disk."""
    tid, rel_path, full_path = args
    try:
        y, sr = librosa.load(full_path, sr=22050, mono=True, duration=30.0)
        if y is None or len(y) == 0:
            raise ValueError("Empty audio signal after decode")
        target_len = int(30.0 * sr)
        if len(y) > target_len:
            y = y[:target_len]
        elif len(y) < target_len:
            y = np.pad(y, (0, target_len - len(y)))
        y = y.astype(np.float32)
        feats = extract_lite_71(y, sr)
        feats["track_id"] = tid
        return True, feats, None
    except Exception as e:
        return False, None, {"track_id": tid, "rel_path": rel_path, "stage": "decode_local", "error": str(e)}


def download_and_extract_remote_track(args):
    """Download a track via RemoteZip and extract Lite-71 features."""
    tid, rel_path, dest_dir = args
    full_path = os.path.join(dest_dir, rel_path)
    # Check if file was saved previously
    if os.path.isfile(full_path) and os.path.getsize(full_path) > 1000:
        return process_local_track((tid, rel_path, full_path))

    os.makedirs(os.path.dirname(full_path), exist_ok=True)
    raw_data = None
    last_err = ""
    for attempt in range(3):
        try:
            z = get_remote_zip()
            raw_data = z.read(rel_path)
            if raw_data and len(raw_data) > 1000:
                # Also save to disk for persistence
                try:
                    with open(full_path, "wb") as f_out:
                        f_out.write(raw_data)
                except Exception:
                    pass
                break
            last_err = f"Data empty or too small: {len(raw_data) if raw_data else 0} bytes"
        except Exception as e:
            last_err = str(e)
            if hasattr(thread_local, "zip"):
                try:
                    thread_local.zip.close()
                except Exception:
                    pass
                delattr(thread_local, "zip")
            time.sleep(0.5 * (attempt + 1))

    if raw_data is None or len(raw_data) <= 1000:
        return False, None, {"track_id": tid, "rel_path": rel_path, "stage": "download_remote", "error": last_err}

    # Decode and extract
    try:
        buf = io.BytesIO(raw_data)
        y, sr = librosa.load(buf, sr=22050, mono=True, duration=30.0)
        if y is None or len(y) == 0:
            raise ValueError("Empty audio signal after decode")
        target_len = int(30.0 * sr)
        if len(y) > target_len:
            y = y[:target_len]
        elif len(y) < target_len:
            y = np.pad(y, (0, target_len - len(y)))
        y = y.astype(np.float32)
        feats = extract_lite_71(y, sr)
        feats["track_id"] = tid
        return True, feats, None
    except Exception as e:
        return False, None, {"track_id": tid, "rel_path": rel_path, "stage": "decode_remote", "error": str(e)}


def save_progress(feat_rows, failed_records):
    cols = ["track_id"] + LITE_FEATURES
    if feat_rows:
        df_f = pd.DataFrame(feat_rows).drop_duplicates(subset=["track_id"])
        # Ensure all columns present
        for c in cols:
            if c not in df_f.columns:
                df_f[c] = np.nan
        df_f[cols].to_csv(FEATS_OUT, index=False)
    if failed_records:
        df_err = pd.DataFrame(failed_records).drop_duplicates(subset=["track_id"])
        df_err.to_csv(FAILED_OUT, index=False)


def main():
    t0 = time.perf_counter()
    print("=== TASK R5-B: MOODWAAVE Full fma_small Lite-71 Extraction ===", flush=True)

    if not os.path.isfile(META_OUT):
        print("Building metadata from tracks.csv...", flush=True)
        tracks = pd.read_csv(FMA_TRACKS_CSV, index_col=0, header=[0, 1, 2])
        sub_col = [c for c in tracks.columns if c[0] == "set" and c[1] == "subset"][0]
        art_col = [c for c in tracks.columns if c[0] == "artist" and c[1] == "id"][0]
        gen_col = [c for c in tracks.columns if c[0] == "track" and c[1] == "genre_top"][0]

        small = tracks[tracks[sub_col] == "small"].copy()
        meta_rows = []
        for tid, row in small.iterrows():
            tid_int = int(tid)
            folder = f"{tid_int:06d}"[:3]
            rel_path = f"fma_small/{folder}/{tid_int:06d}.mp3"
            meta_rows.append({
                "track_id": tid_int,
                "genre": str(row[gen_col]),
                "artist_id": int(row[art_col]),
                "rel_path": rel_path,
            })
        df_meta = pd.DataFrame(meta_rows)
        df_meta.to_csv(META_OUT, index=False)
    else:
        df_meta = pd.read_csv(META_OUT)

    print(f"Total FMA small tracks: {len(df_meta)}, unique artists: {df_meta['artist_id'].nunique()}", flush=True)

    # Resume support: load existing features and failures
    feat_rows = []
    done_tids = set()
    if os.path.isfile(FEATS_OUT):
        df_prev = pd.read_csv(FEATS_OUT)
        done_tids = set(df_prev["track_id"].astype(int).tolist())
        feat_rows = df_prev.to_dict("records")
        print(f"Resuming with {len(done_tids)} features already extracted in {FEATS_OUT}", flush=True)

    failed_records = []
    failed_tids = set()
    if os.path.isfile(FAILED_OUT):
        df_err_prev = pd.read_csv(FAILED_OUT)
        failed_tids = set(df_err_prev["track_id"].astype(int).tolist())
        failed_records = df_err_prev.to_dict("records")
        print(f"Loaded {len(failed_records)} previously failed records from {FAILED_OUT}", flush=True)

    # Phase 1: Local tracks (files already on disk and not yet extracted)
    local_tasks = []
    remote_tasks = []
    for _, r in df_meta.iterrows():
        tid = int(r["track_id"])
        if tid in done_tids or tid in failed_tids:
            continue
        fp = os.path.join(FMA_AUDIO_DIR, r["rel_path"])
        if os.path.isfile(fp) and os.path.getsize(fp) > 1000:
            local_tasks.append((tid, r["rel_path"], fp))
        else:
            remote_tasks.append((tid, r["rel_path"], FMA_AUDIO_DIR))

    print(f"\n--- Phase 1: Extracting {len(local_tasks)} local tracks using multi-process pool ---", flush=True)
    if local_tasks:
        n_workers = os.cpu_count() or 4
        t_loc = time.perf_counter()
        count_loc = 0
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
            for ok, feats, fail_info in ex.map(process_local_track, local_tasks, chunksize=16):
                count_loc += 1
                if ok:
                    feat_rows.append(feats)
                    done_tids.add(feats["track_id"])
                else:
                    failed_records.append(fail_info)
                    failed_tids.add(fail_info["track_id"])

                if count_loc % 200 == 0 or count_loc == len(local_tasks):
                    save_progress(feat_rows, failed_records)
                    el = time.perf_counter() - t_loc
                    rate = count_loc / el if el > 0 else 0
                    eta = (len(local_tasks) - count_loc) / rate if rate > 0 else 0
                    print(f"  [Local] {count_loc}/{len(local_tasks)} ({count_loc/len(local_tasks)*100:.1f}%) | {el:.1f}s | {rate:.1f} trk/s | ETA {eta:.1f}s | fails={len(failed_records)}", flush=True)

        save_progress(feat_rows, failed_records)
        print(f"Phase 1 complete in {time.perf_counter() - t_loc:.1f}s. Extracted total: {len(done_tids)}", flush=True)

    # Phase 2: Remote tracks via RemoteZip (threads with persistent sessions)
    # Filter remote tasks in case any were marked done/failed
    remote_tasks = [t for t in remote_tasks if t[0] not in done_tids and t[0] not in failed_tids]
    print(f"\n--- Phase 2: Downloading & extracting {len(remote_tasks)} remote tracks via RemoteZip ---", flush=True)
    if remote_tasks:
        n_threads = 8
        t_rem = time.perf_counter()
        count_rem = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as ex:
            futs = {ex.submit(download_and_extract_remote_track, task): task for task in remote_tasks}
            for fut in concurrent.futures.as_completed(futs):
                count_rem += 1
                ok, feats, fail_info = fut.result()
                if ok:
                    feat_rows.append(feats)
                    done_tids.add(feats["track_id"])
                else:
                    failed_records.append(fail_info)
                    failed_tids.add(fail_info["track_id"])

                if count_rem % 100 == 0 or count_rem == len(remote_tasks):
                    save_progress(feat_rows, failed_records)
                    el = time.perf_counter() - t_rem
                    rate = count_rem / el if el > 0 else 0
                    eta = (len(remote_tasks) - count_rem) / rate if rate > 0 else 0
                    print(f"  [Remote] {count_rem}/{len(remote_tasks)} ({count_rem/len(remote_tasks)*100:.1f}%) | {el:.1f}s | {rate:.2f} trk/s | ETA {eta:.1f}s | fails={len(failed_records)}", flush=True)

        save_progress(feat_rows, failed_records)
        print(f"Phase 2 complete in {time.perf_counter() - t_rem:.1f}s.", flush=True)

    # Final save
    save_progress(feat_rows, failed_records)
    print(f"\n=== Extraction Summary ===", flush=True)
    print(f"Total tracks in metadata: {len(df_meta)}", flush=True)
    print(f"Usable tracks extracted: {len(done_tids)}", flush=True)
    print(f"Failed tracks: {len(failed_records)}", flush=True)
    print(f"Total time elapsed: {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
