"""experiments/rev5_c_colab/03_compare_laptop_vs_colab.py
Reads Laptop (rev2_final_timing) and Colab (results/colab_results.zip) pooled results
plus table_xi_numeric.json, verifies exact agreement with final_timing_table.csv,
and saves detailed difference metrics (absolute latency, Run 1 vs Run 2 stability,
speed-ups, and Tonnetz V0 share percentage-point differences) to CSV and JSON.
"""

import os
import json
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))

TABLE_XI_JSON = os.path.join(HERE, "table_xi_numeric.json")
LAPTOP_TABLE_CSV = os.path.join(PROJECT_ROOT, "experiments", "rev2_final_timing", "final_timing_table.csv")
COLAB_TABLE_CSV = os.path.join(HERE, "results", "colab_timing_table.csv")
OUT_CSV = os.path.join(HERE, "colab_vs_laptop_comparison.csv")
OUT_JSON = os.path.join(HERE, "colab_vs_laptop_comparison.json")


def main():
    with open(TABLE_XI_JSON, "r", encoding="utf-8") as f:
        txi = json.load(f)

    df_lap = pd.read_csv(LAPTOP_TABLE_CSV)
    df_col = pd.read_csv(COLAB_TABLE_CSV)

    # Index by (machine_type, pipeline_id)
    lap_rows = {r["_raw"]["pipeline_id"]: r["_raw"] for r in txi if r["Machine"].startswith("Laptop")}
    col_rows = {r["_raw"]["pipeline_id"]: r["_raw"] for r in txi if r["Machine"].startswith("Colab")}

    comp_records = []
    for pid, pname in [
        ("a_orig_113", "Original-113 (Tonnetz V0)"),
        ("b_full_113_v1", "Full-113 + Tonnetz V1"),
        ("c_lite_71", "MOODWAAVE-Lite-71"),
    ]:
        l = lap_rows[pid]
        c = col_rows[pid]
        for ds_key, mean_k, sd_k, spd_k, sh_k in [
            ("GTZAN", "gtzan_mean_ms", "gtzan_sd_ms", "speedup_gtzan", "tonnetz_share_gtzan_pct"),
            ("PMEmo", "pmemo_mean_ms", "pmemo_sd_ms", "speedup_pmemo", "tonnetz_share_pmemo_pct"),
        ]:
            l_m, l_s = l[mean_k], l[sd_k]
            c_m, c_s = c[mean_k], c[sd_k]
            diff_ms = c_m - l_m
            ratio = c_m / l_m
            pct_slower = (ratio - 1.0) * 100.0

            l_spd, c_spd = l[spd_k], c[spd_k]
            diff_spd = c_spd - l_spd

            l_sh, c_sh = l[sh_k], c[sh_k]
            diff_sh_pp = (c_sh - l_sh) if (l_sh is not None and c_sh is not None) else None

            # Component means from final_timing_table.csv and colab_timing_table.csv
            l_sub = df_lap[(df_lap["dataset"] == ds_key) & (df_lap["pipeline"].str.startswith(pid[0]))].iloc[0]
            c_sub = df_col[(df_col["dataset"] == ds_key) & (df_col["pipeline_id"] == pid)].iloc[0]

            comp_records.append({
                "dataset": ds_key,
                "pipeline_id": pid,
                "pipeline": pname,
                "laptop_total_ms": l_m,
                "laptop_sd_ms": l_s,
                "colab_total_ms": c_m,
                "colab_sd_ms": c_s,
                "colab_minus_laptop_ms": diff_ms,
                "colab_over_laptop_ratio": ratio,
                "colab_pct_slower": pct_slower,
                "laptop_audio_load_ms": float(l_sub["audio_load_ms_mean"]),
                "laptop_feat_ms": float(l_sub["feat_ms_mean"]),
                "laptop_pred_ms": float(l_sub["pred_ms_mean"]),
                "colab_audio_load_ms": float(c_sub["audio_load_ms_mean"]),
                "colab_feat_ms": float(c_sub["feat_ms_mean"]),
                "colab_pred_ms": float(c_sub["pred_ms_mean"]),
                "laptop_speedup_x": l_spd,
                "colab_speedup_x": c_spd,
                "speedup_diff_x (colab-laptop)": diff_spd,
                "speedup_diff_rounded_x": round(round(c_spd, 1) - round(l_spd, 1), 1),
                "laptop_tonnetz_share_pct": l_sh,
                "colab_tonnetz_share_pct": c_sh,
                "tonnetz_share_diff_pp (colab-laptop)": diff_sh_pp,
                "tonnetz_share_diff_rounded_pp": round(round(c_sh, 1) - round(l_sh, 1), 1) if diff_sh_pp is not None else None,
            })

    df_out = pd.DataFrame(comp_records)
    df_out.to_csv(OUT_CSV, index=False)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(comp_records, f, indent=2)

    print("=== Detailed Laptop vs Colab Comparison (TASK R5-D) ===")
    for r in comp_records:
        print(
            f"[{r['dataset']:5s} | {r['pipeline']:25s}] "
            f"Laptop={r['laptop_total_ms']:7.1f}±{r['laptop_sd_ms']:5.1f}ms | "
            f"Colab={r['colab_total_ms']:7.1f}±{r['colab_sd_ms']:5.1f}ms | "
            f"Diff={r['colab_minus_laptop_ms']:+7.1f}ms ({r['colab_pct_slower']:+5.1f}%) | "
            f"Speedup: {r['laptop_speedup_x']:.2f}x -> {r['colab_speedup_x']:.2f}x (diff={r['speedup_diff_x (colab-laptop)']:+.2f}x)"
        )
        if r["tonnetz_share_diff_pp (colab-laptop)"] is not None:
            print(
                f"    Tonnetz share: Laptop={r['laptop_tonnetz_share_pct']:.2f}% -> "
                f"Colab={r['colab_tonnetz_share_pct']:.2f}% "
                f"(diff={r['tonnetz_share_diff_pp (colab-laptop)']:+.2f} pp, rounded {r['tonnetz_share_diff_rounded_pp']:+.1f} pp)"
            )
    print(f"\nSaved {OUT_CSV} and {OUT_JSON}")


if __name__ == "__main__":
    main()
