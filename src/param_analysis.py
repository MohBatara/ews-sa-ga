"""
param_analysis.py
Tahap 7: analisis pengaruh variasi parameter SA dan GA.

Rancangan:
  - Satu parameter divariasikan, parameter lain tetap pada nilai bawaan (DEFAULT_PARAMS).
  - Setiap nilai dijalankan R replikasi (bawaan 10) dengan seed 1..R, anggaran 5.000 evaluasi.
  - Ukuran: rata-rata BIC, tingkat keberhasilan (mencapai BIC* = BIC terbaik yang pernah
    ditemukan), rata-rata evaluasi s.d. BIC terbaik, dan rata-rata evaluasi terpakai.
  - Satu objek BIC (cache) dipakai bersama untuk mempercepat; jumlah evaluasi tetap dihitung
    per pemanggilan, sehingga ukuran efisiensi tidak terpengaruh. Waktu tidak dibandingkan di sini.

Keluaran:
  results/param_runs.csv     : satu baris per run
  results/param_summary.csv  : ringkasan per parameter dan nilai

Cara menjalankan:
    python src/param_analysis.py              # 10 replikasi per nilai
    python src/param_analysis.py --reps 5     # lebih cepat untuk percobaan
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import eval_to_best
from ga import run_ga
from model import BICObjective, load_dataset
from sa import run_sa

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_DIR / "results"

# Parameter yang divariasikan dan nilai-nilainya
EXPERIMENTS = [
    ("SA", "alpha", [0.80, 0.90, 0.95, 0.99]),
    ("SA", "L", [10, 25, 50, 100]),
    ("SA", "init", ["acak", "kosong", "penuh"]),
    ("GA", "pop_size", [10, 20, 50, 100]),
    ("GA", "pm", [0.01, 0.03125, 0.1, 0.2]),
    ("GA", "crossover", ["satu", "dua", "seragam"]),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=10, help="replikasi per nilai parameter")
    ap.add_argument("--budget", type=int, default=5000, help="anggaran evaluasi BIC per run")
    args = ap.parse_args()

    d = load_dataset()
    k = len(d["names"])
    obj = BICObjective(d["X_train"], d["y_train"])   # cache dipakai bersama semua run
    total = sum(len(v) for _, _, v in EXPERIMENTS) * args.reps
    rows, done, t0 = [], 0, time.perf_counter()

    for algo, param, values in EXPERIMENTS:
        for value in values:
            for seed in range(1, args.reps + 1):
                if algo == "SA":
                    res = run_sa(obj, k, {param: value, "max_eval": args.budget}, seed=seed)
                else:
                    res = run_ga(obj, k, {param: value, "max_eval": args.budget, "max_gen": 10_000}, seed=seed)
                rows.append({"algo": algo, "param": param, "value": str(value), "seed": seed,
                             "bic": res["best_bic"], "n_vars": int(res["best_s"].sum()),
                             "eval_to_best": eval_to_best(res["history"]),
                             "n_eval_used": res["n_eval"], "stop_reason": res["stop_reason"]})
                done += 1
                print(f"\r  run {done}/{total} ({time.perf_counter() - t0:.0f} detik)", end="", flush=True)
    print()

    df = pd.DataFrame(rows)
    # BIC*: terbaik dari analisis ini dan dari tahap perbandingan (bila ada)
    bic_star = df["bic"].min()
    cmp_file = OUT_DIR / "compare_runs.csv"
    if cmp_file.exists():
        bic_star = min(bic_star, pd.read_csv(cmp_file)["bic"].min())
    df["success"] = (df["bic"] - bic_star) < 1e-6
    OUT_DIR.mkdir(exist_ok=True)
    df.to_csv(OUT_DIR / "param_runs.csv", index=False)

    summary = (df.groupby(["algo", "param", "value"], sort=False)
                 .agg(rata_bic=("bic", "mean"), sd_bic=("bic", "std"), keberhasilan=("success", "mean"),
                      eval_ke_terbaik=("eval_to_best", "mean"), eval_terpakai=("n_eval_used", "mean"),
                      jumlah_variabel=("n_vars", "mean"))
                 .reset_index())
    summary.to_csv(OUT_DIR / "param_summary.csv", index=False)

    print(f"\nBIC* = {bic_star:.2f} | {args.reps} replikasi per nilai | anggaran {args.budget} evaluasi\n")
    for (algo, param), g in summary.groupby(["algo", "param"], sort=False):
        print(f"{algo} - variasi {param}")
        print(f"  {'nilai':>10} {'rata BIC':>10} {'SB BIC':>8} {'berhasil':>9} {'eval s.d. terbaik':>18} {'eval terpakai':>14}")
        for _, r in g.iterrows():
            print(f"  {r['value']:>10} {r['rata_bic']:>10.2f} {r['sd_bic']:>8.2f} {r['keberhasilan']:>9.0%} "
                  f"{r['eval_ke_terbaik']:>18.0f} {r['eval_terpakai']:>14.0f}")
        print()
    print(f"Tersimpan: results/param_runs.csv dan results/param_summary.csv "
          f"(total {time.perf_counter() - t0:.0f} detik)")


if __name__ == "__main__":
    main()
