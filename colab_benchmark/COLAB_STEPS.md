# MOODWAAVE — Step-by-Step Google Colab Benchmark Guide

This guide walks you through running the **MOODWAAVE** single-thread CPU latency benchmark on Google Colab so we can compare a second machine (Colab CPU VM) directly against the laptop baseline.

**Estimated Runtime on Colab CPU:** **About 1 to 1.5 hours total** (~30–45 minutes for Run 1 Forward + ~30–45 minutes for Run 2 Reverse).  
Because results are saved after **every single track**, if Colab disconnects partway through, you lose zero completed tracks.

---

## Before You Start: Files Needed on Your Computer
Make sure you have both of these files from `experiments/rev5_c_colab/`:
1. `colab_benchmark.ipynb` (the Colab notebook)
2. `colab_bundle.zip` (the self-contained bundle with scripts, models, feature tables, and 202 audio files)

---

## Step 1: Open the Notebook in Google Colab
1. Go to [https://colab.research.google.com/](https://colab.research.google.com/) and sign in with your Google account.
2. In the welcome dialog, click **Upload** (top tab) and select `colab_benchmark.ipynb`.
3. Once open, check the top-right corner and make sure it says **Connect** (or **RAM / Disk** once connected).  
   - **Important:** Do **not** select a GPU or TPU runtime! We specifically want the standard **CPU** runtime (`Runtime -> Change runtime type -> CPU -> Save`).

---

## Step 2: Upload `colab_bundle.zip` (`188.7 MB` / `180 MiB`) to Colab
> **Important:** Google Colab's built-in sidebar upload often stalls or truncates files larger than 100 MB (which causes an `End-of-central-directory signature not found` error at ~111 MB). **Uploading via Google Drive is strongly recommended** because it is fast, resumable, and verifies 100% completion.

### Option A (Recommended — Google Drive):
1. Open [Google Drive](https://drive.google.com/) in another tab and upload `colab_bundle.zip` into **My Drive** (`MyDrive/colab_bundle.zip`). Wait until Drive shows the upload is 100% complete (~180 MiB).
2. When you run **Cell 2** in Colab, it will automatically ask permission to mount Google Drive, verify the full `180 MiB` zip checksum, copy it into Colab, and unzip it.

### Option B (Direct Colab Files Sidebar):
1. Click the **Files** folder icon on the far-left sidebar of Colab.
2. Click **Upload to session storage** and select `colab_bundle.zip`.
3. **Wait until the circular upload progress icon at the bottom-left of the Files pane disappears completely** before running Cell 2. If `ls -lh` shows less than `180M` (for example `111M`), the browser dropped the upload — delete the partial file in Colab and use **Option A (Google Drive)** instead.

---

## Step 3: Run Cells 0 to 4 (Setup & Smoke Test, ~2–3 minutes)
Click each cell in order and press `Shift + Enter` (or click the **Play** button on the left of the cell):

1. **Cell 0 (Thread settings):** Sets single-thread environment variables (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `NUMBA_NUM_THREADS=1`) before any library loads. Runs in <1 second.
2. **Cell 1 (Machine specs):** Records Colab's CPU model, Linux OS version, and core count into `results/machine.txt`. Runs in ~1 second.
3. **Cell 2 (Unzip bundle):** Unpacks `colab_bundle.zip` and checks that all 100 GTZAN WAVs and 100 PMEmo MP3s + warm-up tracks are in place. Runs in ~5–10 seconds.
4. **Cell 3 (Install packages & log versions):** Installs `librosa==0.11.0` first and remaining pinned packages from `requirements_colab.txt` (automatically falling back cleanly if a pin doesn't match Colab's Python version), checks `ffmpeg`, and writes `results/versions.txt`. Runs in ~30–60 seconds.
5. **Cell 4 (Smoke test on 3 tracks):** Tests pipelines `a`, `b`, and `c` on 3 GTZAN + 3 PMEmo tracks (+ 1 warm-up each). Runs in **~45–60 seconds**.  
   - Confirm it prints `Done cleanly.` without errors before starting the full benchmark.

---

## Step 4: Run Cell 5 — Full Forward Pass (~30–45 minutes)
1. Click **Cell 5** and run it.
2. You will see track-by-track progress lines showing latencies (`a=...ms b=...ms c=...ms`) and remaining ETA.
3. Keep the Colab browser tab open (don't put your computer to sleep) while it finishes all 100 GTZAN WAV and 100 PMEmo MP3 tracks (~30–45 min).
4. **If Colab disconnects midway:** Do not worry!
   - Reconnect to the runtime, check the Files sidebar: if `/content/results/colab_timing_run1_forward.csv` is still there, simply run **Cell 0**, skip Cells 1–2 if files are still unpacked (or re-run Cells 0–3 quickly if the VM reset — check `ls results/` first; if the VM completely recycled, you will need to re-upload `colab_bundle.zip` only if `/content` was wiped). As long as `/content/results/colab_timing_run1_forward.csv` exists on disk, re-running **Cell 5** automatically skips every finished track and resumes right where it stopped!

---

## Step 5: Run Cell 6 — Full Reverse Pass (~30–45 minutes)
1. Once Cell 5 prints `Done cleanly.`, click **Cell 6** and run it.
2. Cell 6 evaluates all 100 GTZAN and 100 PMEmo tracks in exact reverse order (~30–45 min).
3. When Cell 6 completes, it automatically compiles `results/colab_timing_table.csv`, `results/colab_timing_per_track.csv`, `results/colab_timing_raw_all_runs.csv`, and `results/colab_timing_runs_comparison.csv`.

---

## Step 6: Run Cell 7 — Download `colab_results.zip`
1. Run **Cell 7**.
2. Your browser will automatically download **`colab_results.zip`** (containing all per-track CSVs, run logs, `machine.txt`, `versions.txt`, and `environment.json`).
   - *If your browser blocks the automatic download:* Right-click `colab_results.zip` in the Colab left **Files** sidebar and choose **Download**.

---

## Step 7: Generate Table XI Locally on Your Laptop
1. Place the downloaded `colab_results.zip` into:
   `d:\Projects\music_ml_project\experiments\rev5_c_colab\colab_results.zip`
2. Run the aggregation script in the project root:
   ```powershell
   .\venv\Scripts\python.exe experiments\rev5_c_colab\aggregate_colab.py
   ```
3. This updates [`table_xi.csv`](table_xi.csv) and [`table_xi.tex`](table_xi.tex) with both the Laptop and Colab rows pooled identically across Run 1 and Run 2!
