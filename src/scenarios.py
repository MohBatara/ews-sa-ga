"""
scenarios.py
Tahap 8: rancangan skenario percobaan SA dan GA.

Skenario 1 - Data simulasi (kebenaran diketahui) + ukuran masalah
  - Data logistik dibangkitkan sendiri: n = 2.000 pengamatan, k kandidat variabel
    berkorelasi (korelasi antar-kolom 0,5^|i-j|), hanya 6 variabel yang benar-benar berpengaruh.
  - Ukuran masalah: k = 20 (2^20 ~ 1 juta model) dan k = 40 (2^40 ~ 1,1 triliun model).
  - Tiap replikasi memakai data baru (seed berbeda), lalu SA dan GA dijalankan pada data yang sama.
  - Pertanyaan: apakah SA/GA menemukan variabel yang benar? Apakah BIC yang ditemukan
    sudah sebaik (atau lebih baik dari) BIC model yang benar?

Skenario 2 - Anggaran evaluasi (data EWS asli)
  - Anggaran 1.000 / 5.000 / 10.000 evaluasi BIC, SA dan GA dengan parameter bawaan.
  - Pertanyaan: bagaimana kualitas solusi berubah bila anggaran ditambah, dan apakah
    SA menyusul GA ketika jadwal pendinginannya (~9.000 evaluasi) sempat selesai?

Keluaran:
  results/scenario_sim_runs.csv      results/scenario_sim_summary.csv
  results/scenario_budget_runs.csv   results/scenario_budget_summary.csv

Cara menjalankan:
    python src/scenarios.py              # 10 replikasi (sekitar 5-8 menit)
    python src/scenarios.py --reps 3     # percobaan cepat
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

# ---------------- Pengaturan skenario 1 (simulasi) ----------------
SIM_N = 2000                                    # jumlah pengamatan
SIM_SIZES = [20, 40]                            # ukuran masalah (jumlah kandidat variabel)
TRUE_IDX = [0, 3, 7, 11, 15, 18]                # posisi variabel yang benar (sama untuk k=20 dan k=40)
TRUE_BETA = [1.0, -0.8, 0.6, -0.5, 0.4, 0.3]    # efek kuat sampai lemah
INTERCEPT = -1.5                                # menghasilkan sekitar 20-25% kejadian Y=1
RHO = 0.5                                       # korelasi antar-kolom: RHO^|i-j|
SIM_BUDGET = 5000

# ---------------- Pengaturan skenario 2 (anggaran) ----------------
BUDGETS = [1000, 5000, 10_000]

GA_NO_GEN_LIMIT = {"max_gen": 10_000}           # agar GA berhenti karena anggaran/stagnasi saja


def simulate(k: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bangkitkan satu data logistik dengan 6 variabel benar. Mengembalikan X, y, s_benar."""
    rng = np.random.default_rng(10_000 + seed)
    idx = np.arange(k)
    cov = RHO ** np.abs(idx[:, None] - idx[None, :])            # matriks korelasi AR(1)
    X = rng.multivariate_normal(np.zeros(k), cov, size=SIM_N)
    beta = np.zeros(k)
    beta[TRUE_IDX] = TRUE_BETA
    prob = 1.0 / (1.0 + np.exp(-(INTERCEPT + X @ beta)))
    y = (rng.random(SIM_N) < prob).astype(float)
    s_true = np.zeros(k, dtype=int)
    s_true[TRUE_IDX] = 1
    return X, y, s_true


def run_algo(algo: str, obj: BICObjective, k: int, budget: int, seed: int) -> dict:
    if algo == "SA":
        return run_sa(obj, k, {"max_eval": budget}, seed=seed)
    return run_ga(obj, k, {"max_eval": budget, **GA_NO_GEN_LIMIT}, seed=seed)


def progress(done: int, total: int, t0: float, label: str) -> None:
    print(f"\r  {label}: run {done}/{total} ({time.perf_counter() - t0:.0f} detik)", end="", flush=True)


# ======================================================================
# Skenario 1: data simulasi dan ukuran masalah
# ======================================================================
def scenario_simulation(reps: int, t0: float) -> pd.DataFrame:
    rows, done, total = [], 0, len(SIM_SIZES) * reps * 2
    for k in SIM_SIZES:
        for seed in range(1, reps + 1):
            X, y, s_true = simulate(k, seed)
            obj = BICObjective(X, y)                      # cache baru untuk tiap data
            bic_true = obj(s_true)
            for algo in ["SA", "GA"]:
                start = obj.n_eval
                res = run_algo(algo, obj, k, SIM_BUDGET, seed)
                s = res["best_s"]
                tp = int(np.sum((s == 1) & (s_true == 1)))   # variabel benar yang terpilih
                fp = int(np.sum((s == 1) & (s_true == 0)))   # variabel palsu yang ikut terpilih
                rows.append({"k": k, "seed": seed, "algo": algo, "bic": res["best_bic"],
                             "bic_true": bic_true, "selisih_vs_benar": res["best_bic"] - bic_true,
                             "benar_terpilih": tp, "palsu_terpilih": fp,
                             "tepat_sama": bool(np.array_equal(s, s_true)),
                             "eval_to_best": eval_to_best(res["history"]),
                             "n_eval_used": res["n_eval"], "seconds": res["seconds"]})
                done += 1
                progress(done, total, t0, "skenario 1")
    print()
    df = pd.DataFrame(rows)
    # BIC* per data = terbaik di antara SA, GA, dan model benar pada data yang sama
    best = df.groupby(["k", "seed"])["bic"].transform("min")
    df["bic_star"] = np.minimum(best, df["bic_true"])
    df["success"] = (df["bic"] - df["bic_star"]) < 1e-6
    return df


# ======================================================================
# Skenario 2: anggaran evaluasi pada data EWS asli
# ======================================================================
def scenario_budget(reps: int, t0: float) -> tuple[pd.DataFrame, float]:
    d = load_dataset()
    k = len(d["names"])
    obj = BICObjective(d["X_train"], d["y_train"])   # cache bersama; evaluasi tetap dihitung per run
    rows, done, total = [], 0, len(BUDGETS) * reps * 2
    for budget in BUDGETS:
        for seed in range(1, reps + 1):
            for algo in ["SA", "GA"]:
                res = run_algo(algo, obj, k, budget, seed)
                rows.append({"budget": budget, "seed": seed, "algo": algo, "bic": res["best_bic"],
                             "n_vars": int(res["best_s"].sum()),
                             "eval_to_best": eval_to_best(res["history"]),
                             "n_eval_used": res["n_eval"], "stop_reason": res["stop_reason"]})
                done += 1
                progress(done, total, t0, "skenario 2")
    print()
    df = pd.DataFrame(rows)
    bic_star = df["bic"].min()
    for f in ["compare_runs.csv", "param_runs.csv"]:     # BIC terbaik yang pernah ditemukan
        if (OUT_DIR / f).exists():
            bic_star = min(bic_star, pd.read_csv(OUT_DIR / f)["bic"].min())
    df["success"] = (df["bic"] - bic_star) < 1e-6
    return df, bic_star


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=10, help="replikasi per pengaturan")
    args = ap.parse_args()
    OUT_DIR.mkdir(exist_ok=True)
    t0 = time.perf_counter()

    # ---------------- Skenario 1 ----------------
    sim = scenario_simulation(args.reps, t0)
    sim.to_csv(OUT_DIR / "scenario_sim_runs.csv", index=False)
    sim_sum = (sim.groupby(["k", "algo"])
                  .agg(rata_selisih_vs_benar=("selisih_vs_benar", "mean"),
                       benar_terpilih=("benar_terpilih", "mean"), palsu_terpilih=("palsu_terpilih", "mean"),
                       tepat_sama=("tepat_sama", "mean"), keberhasilan=("success", "mean"),
                       eval_ke_terbaik=("eval_to_best", "mean"), eval_terpakai=("n_eval_used", "mean"),
                       detik=("seconds", "mean"))
                  .reset_index())
    sim_sum.to_csv(OUT_DIR / "scenario_sim_summary.csv", index=False)

    print(f"\nSKENARIO 1 - data simulasi (n = {SIM_N}, 6 variabel benar, anggaran {SIM_BUDGET}, "
          f"{args.reps} replikasi)")
    print("  selisih vs benar = BIC ditemukan - BIC model benar (<= 0 berarti pencarian berhasil)")
    print(f"  {'k':>3} {'metode':>6} {'selisih':>9} {'benar(6)':>9} {'palsu':>6} {'tepat':>6} "
          f"{'berhasil':>9} {'eval s.d. terbaik':>18} {'eval terpakai':>14} {'detik':>6}")
    for _, r in sim_sum.iterrows():
        print(f"  {r['k']:>3} {r['algo']:>6} {r['rata_selisih_vs_benar']:>9.2f} {r['benar_terpilih']:>9.1f} "
              f"{r['palsu_terpilih']:>6.1f} {r['tepat_sama']:>6.0%} {r['keberhasilan']:>9.0%} "
              f"{r['eval_ke_terbaik']:>18.0f} {r['eval_terpakai']:>14.0f} {r['detik']:>6.2f}")

    # ---------------- Skenario 2 ----------------
    bud, bic_star = scenario_budget(args.reps, t0)
    bud.to_csv(OUT_DIR / "scenario_budget_runs.csv", index=False)
    bud_sum = (bud.groupby(["budget", "algo"])
                  .agg(rata_bic=("bic", "mean"), sd_bic=("bic", "std"), keberhasilan=("success", "mean"),
                       eval_ke_terbaik=("eval_to_best", "mean"), eval_terpakai=("n_eval_used", "mean"),
                       jumlah_variabel=("n_vars", "mean"))
                  .reset_index())
    bud_sum.to_csv(OUT_DIR / "scenario_budget_summary.csv", index=False)

    print(f"\nSKENARIO 2 - anggaran evaluasi, data EWS asli (BIC* = {bic_star:.2f}, {args.reps} replikasi)")
    print(f"  {'anggaran':>8} {'metode':>6} {'rata BIC':>10} {'SB BIC':>8} {'berhasil':>9} "
          f"{'eval s.d. terbaik':>18} {'eval terpakai':>14}")
    for _, r in bud_sum.iterrows():
        print(f"  {r['budget']:>8} {r['algo']:>6} {r['rata_bic']:>10.2f} {r['sd_bic']:>8.2f} "
              f"{r['keberhasilan']:>9.0%} {r['eval_ke_terbaik']:>18.0f} {r['eval_terpakai']:>14.0f}")

    print("\n  Alasan berhenti (jumlah run):")
    reasons = bud.groupby(["budget", "algo"])["stop_reason"].agg(lambda s: s.value_counts().to_dict())
    for (budget, algo), counts in reasons.items():
        print(f"  {budget:>8} {algo:>3}: " + "; ".join(f"{v}x {r}" for r, v in counts.items()))

    print(f"\nTersimpan di folder results/ (total {time.perf_counter() - t0:.0f} detik)")


if __name__ == "__main__":
    main()
