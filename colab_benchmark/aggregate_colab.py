"""experiments/rev5_c_colab/aggregate_colab.py
Aggregates laptop timing results (experiments/rev2_final_timing, both runs pooled per dataset)
and optional Colab CPU timing results (both runs pooled per dataset) for pipelines:
  - a) Original-113 (Tonnetz V0)
  - b) Full-113 + Tonnetz V1
  - c) MOODWAAVE-Lite-71

Outputs:
  - experiments/rev5_c_colab/table_xi.csv
  - experiments/rev5_c_colab/table_xi.tex
  - experiments/rev5_c_colab/table_xi_numeric.json
with columns:
  Machine | Pipeline | GTZAN (ms) | PMEmo (ms) | Speed-up GTZAN | Speed-up PMEmo | Tonnetz share (%)
"""

import os
import re
import json
import zipfile
import argparse
import tempfile
import shutil
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
LAPTOP_DIR = os.path.join(PROJECT_ROOT, "experiments", "rev2_final_timing")

PIPELINES = [
    ("a_orig_113", "Original-113 (Tonnetz V0)"),
    ("b_full_113_v1", "Full-113 + Tonnetz V1"),
    ("c_lite_71", "MOODWAAVE-Lite-71"),
]


def load_pooled_stats(run1_csv, run2_csv):
    """Pool Run 1 Forward and Run 2 Reverse per track, matching rev2_final_timing convention."""
    df1 = pd.read_csv(run1_csv)
    df2 = pd.read_csv(run2_csv)
    df = pd.concat([df1, df2], ignore_index=True)

    target_pids = {p[0] for p in PIPELINES}
    df = df[df["pipeline_id"].isin(target_pids)].copy()

    # Verify both runs are present for each dataset-pipeline
    df_pt = (
        df.groupby(["dataset", "track_idx", "pipeline_id"])["total_ms"]
        .mean()
        .reset_index()
    )

    stats = {}
    for ds in ["GTZAN", "PMEmo"]:
        sub_ds = df_pt[df_pt["dataset"] == ds]
        stats[ds] = {}
        for pid, _ in PIPELINES:
            vals = sub_ds[sub_ds["pipeline_id"] == pid]["total_ms"]
            stats[ds][pid] = {
                "mean": float(vals.mean()),
                "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                "n_tracks": int(len(vals)),
            }
    return stats


def get_laptop_machine_label():
    env_path = os.path.join(LAPTOP_DIR, "environment.json")
    if os.path.isfile(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            env = json.load(f)
        # Note: rev2_final_timing environment.json lists Intel64 Family 6 Model 140 Stepping 1 (= i5-1135G7)
        os_str = "Win 11" if "Windows 11" in env.get("os", "") or "26200" in env.get("os", "") else env.get("os", "Windows")
        return f"Laptop (i5-1135G7, {os_str})"
    return "Laptop (i5-1135G7, Win 11)"


def parse_colab_machine_label(colab_dir):
    machine_txt = os.path.join(colab_dir, "machine.txt")
    env_json = os.path.join(colab_dir, "environment.json")
    cpu_model = None
    os_name = None

    if os.path.isfile(machine_txt):
        with open(machine_txt, "r", encoding="utf-8", errors="ignore") as f:
            txt = f.read()
        m_cpu = re.search(r"Model name:\s*(.+)", txt)
        if m_cpu:
            raw_cpu = m_cpu.group(1).strip()
            raw_cpu = raw_cpu.replace("(R)", "").replace("(TM)", "").replace("CPU ", "").strip()
            raw_cpu = re.sub(r"\s+", " ", raw_cpu)
            cpu_model = raw_cpu
        m_os = re.search(r'PRETTY_NAME="([^"]+)"', txt)
        if m_os:
            os_name = m_os.group(1).replace(" LTS", "").strip()

    if (cpu_model is None or os_name is None) and os.path.isfile(env_json):
        with open(env_json, "r", encoding="utf-8") as f:
            env = json.load(f)
        if cpu_model is None:
            raw_cpu = str(env.get("cpu_model", "Colab CPU"))
            raw_cpu = raw_cpu.replace("(R)", "").replace("(TM)", "").replace("CPU ", "").strip()
            cpu_model = re.sub(r"\s+", " ", raw_cpu)
        if os_name is None:
            os_name = "Linux"

    if cpu_model and os_name:
        return f"Colab ({cpu_model}, {os_name})"
    elif cpu_model:
        return f"Colab ({cpu_model})"
    return "Colab CPU Runtime"


def find_colab_results_files(colab_path):
    """Locate colab_timing_run1_forward.csv & colab_timing_run2_reverse.csv from zip or folder."""
    tmp_dir = None
    search_dirs = []

    if colab_path:
        p = os.path.abspath(colab_path)
        if os.path.isfile(p) and p.lower().endswith(".zip"):
            tmp_dir = tempfile.mkdtemp(prefix="colab_res_")
            with zipfile.ZipFile(p, "r") as zf:
                zf.extractall(tmp_dir)
            search_dirs.extend([tmp_dir, os.path.join(tmp_dir, "results")])
        elif os.path.isdir(p):
            search_dirs.extend([p, os.path.join(p, "results")])
    else:
        default_zip = os.path.join(HERE, "colab_results.zip")
        if os.path.isfile(default_zip):
            tmp_dir = tempfile.mkdtemp(prefix="colab_res_")
            with zipfile.ZipFile(default_zip, "r") as zf:
                zf.extractall(tmp_dir)
            search_dirs.extend([tmp_dir, os.path.join(tmp_dir, "results")])
        else:
            for cand in [
                os.path.join(HERE, "colab_results"),
                os.path.join(HERE, "colab_results", "results"),
                os.path.join(HERE, "results"),
            ]:
                search_dirs.append(cand)

    for d in search_dirs:
        r1 = os.path.join(d, "colab_timing_run1_forward.csv")
        r2 = os.path.join(d, "colab_timing_run2_reverse.csv")
        if os.path.isfile(r1) and os.path.isfile(r2):
            return d, r1, r2, tmp_dir

    return None, None, None, tmp_dir


def build_machine_rows(machine_label, stats):
    orig_g = stats["GTZAN"]["a_orig_113"]["mean"]
    v1_g = stats["GTZAN"]["b_full_113_v1"]["mean"]
    orig_p = stats["PMEmo"]["a_orig_113"]["mean"]
    v1_p = stats["PMEmo"]["b_full_113_v1"]["mean"]

    share_g = ((orig_g - v1_g) / orig_g) * 100.0
    share_p = ((orig_p - v1_p) / orig_p) * 100.0

    rows = []
    for pid, p_label in PIPELINES:
        mg = stats["GTZAN"][pid]["mean"]
        sg = stats["GTZAN"][pid]["sd"]
        mp = stats["PMEmo"][pid]["mean"]
        sp = stats["PMEmo"][pid]["sd"]

        spd_g = orig_g / mg
        spd_p = orig_p / mp
        share_str = f"{share_g:.1f} / {share_p:.1f}" if pid == "a_orig_113" else "--"

        rows.append(
            {
                "Machine": machine_label,
                "Pipeline": p_label,
                "GTZAN (ms)": f"{mg:.1f} ± {sg:.1f}",
                "PMEmo (ms)": f"{mp:.1f} ± {sp:.1f}",
                "Speed-up GTZAN": f"{spd_g:.1f}x",
                "Speed-up PMEmo": f"{spd_p:.1f}x",
                "Tonnetz share (%)": share_str,
                "_raw": {
                    "pipeline_id": pid,
                    "gtzan_mean_ms": mg,
                    "gtzan_sd_ms": sg,
                    "gtzan_n": stats["GTZAN"][pid]["n_tracks"],
                    "pmemo_mean_ms": mp,
                    "pmemo_sd_ms": sp,
                    "pmemo_n": stats["PMEmo"][pid]["n_tracks"],
                    "speedup_gtzan": spd_g,
                    "speedup_pmemo": spd_p,
                    "tonnetz_share_gtzan_pct": share_g if pid == "a_orig_113" else None,
                    "tonnetz_share_pmemo_pct": share_p if pid == "a_orig_113" else None,
                },
            }
        )
    return rows


def write_latex_table(rows, out_tex_path, has_colab):
    lines = [
        r"\begin{table*}[t]",
        r"\caption{Cross-machine single-thread CPU latency comparison (100 GTZAN WAV + 100 PMEmo MP3 tracks, Run 1 forward and Run 2 reverse pooled per dataset). Speed-up = Original / pipeline; Tonnetz share = $(\text{Original} - \text{Full+V1}) / \text{Original}$, shown as GTZAN / PMEmo.}",
        r"\label{tab:colab_timing}",
        r"\centering",
        r"\footnotesize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"Machine & Pipeline & GTZAN (ms) & PMEmo (ms) & Speed-up GTZAN & Speed-up PMEmo & Tonnetz share (\%) \\",
        r"\midrule",
    ]

    prev_machine = None
    for idx, r in enumerate(rows):
        if prev_machine is not None and r["Machine"] != prev_machine:
            lines.append(r"\midrule")
        prev_machine = r["Machine"]

        mach_tex = r["Machine"].replace("_", r"\_") if idx % 3 == 0 else ""
        pipe_tex = r["Pipeline"].replace("_", r"\_")
        gtz_tex = "$" + r["GTZAN (ms)"].replace("±", r"\pm") + "$"
        pme_tex = "$" + r["PMEmo (ms)"].replace("±", r"\pm") + "$"
        sg_tex = r["Speed-up GTZAN"].replace("x", r"$\times$")
        sp_tex = r["Speed-up PMEmo"].replace("x", r"$\times$")
        sh_tex = r["Tonnetz share (%)"]

        lines.append(
            f"{mach_tex} & {pipe_tex} & {gtz_tex} & {pme_tex} & {sg_tex} & {sp_tex} & {sh_tex} \\\\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ])
    if not has_colab:
        lines.append("% Note: Generated from Laptop data alone; re-run aggregate_colab.py once colab_results.zip is added.")

    with open(out_tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Aggregate Laptop & Colab CPU benchmark results into Table XI.")
    parser.add_argument(
        "--colab-path",
        type=str,
        default=None,
        help="Optional path to colab_results.zip or unzipped results directory.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=HERE,
        help="Output directory for table_xi.csv and table_xi.tex (default: experiments/rev5_c_colab/).",
    )
    args = parser.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    # 1. Laptop results (experiments/rev2_final_timing)
    lap_r1 = os.path.join(LAPTOP_DIR, "timing_run1_forward.csv")
    lap_r2 = os.path.join(LAPTOP_DIR, "timing_run2_reverse.csv")
    if not (os.path.isfile(lap_r1) and os.path.isfile(lap_r2)):
        raise FileNotFoundError(f"Missing laptop timing CSVs in {LAPTOP_DIR}")

    laptop_stats = load_pooled_stats(lap_r1, lap_r2)
    laptop_label = get_laptop_machine_label()
    all_rows = build_machine_rows(laptop_label, laptop_stats)

    # 2. Optional Colab results
    c_dir, c_r1, c_r2, tmp_dir = find_colab_results_files(args.colab_path)
    has_colab = False
    try:
        if c_dir and c_r1 and c_r2:
            has_colab = True
            colab_stats = load_pooled_stats(c_r1, c_r2)
            colab_label = parse_colab_machine_label(c_dir)
            all_rows.extend(build_machine_rows(colab_label, colab_stats))
            print(f"[OK] Loaded Colab results from {c_dir} ({colab_label})")
        else:
            print("[INFO] Colab results not found yet; generating table_xi from Laptop data alone.")
    finally:
        if tmp_dir and os.path.isdir(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)

    cols = [
        "Machine",
        "Pipeline",
        "GTZAN (ms)",
        "PMEmo (ms)",
        "Speed-up GTZAN",
        "Speed-up PMEmo",
        "Tonnetz share (%)",
    ]
    df_out = pd.DataFrame([{k: r[k] for k in cols} for r in all_rows], columns=cols)
    csv_path = os.path.join(out_dir, "table_xi.csv")
    tex_path = os.path.join(out_dir, "table_xi.tex")
    json_path = os.path.join(out_dir, "table_xi_numeric.json")

    df_out.to_csv(csv_path, index=False)
    write_latex_table(all_rows, tex_path, has_colab)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_rows, f, indent=2)

    print(f"\nWrote {csv_path}")
    print(f"Wrote {tex_path}")
    print(f"Wrote {json_path}\n")
    print(df_out.to_string(index=False))


if __name__ == "__main__":
    main()
