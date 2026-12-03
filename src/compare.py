"""
compare.py
Tahap 6: perbandingan kinerja SA vs GA dengan banyak replikasi.

Rancangan perbandingan (agar adil):
  - Kedua algoritma memakai fungsi tujuan yang sama (BIC model logit, data latih).
  - Anggaran evaluasi BIC yang sama per run (bawaan 5.000).
  - Replikasi R kali (bawaan 30) dengan seed 1..R; seed yang sama dipakai SA dan GA.
  - Setiap run memakai objek BIC baru (cache kosong) agar waktu komputasi sebanding.

Ukuran yang dicatat per run:
  - BIC akhir dan jumlah variabel terpilih
  - berhasil: apakah mencapai BIC terbaik yang pernah ditemukan semua run (BIC*)
  - evaluasi sampai BIC terbaik run itu pertama kali tercapai (ukuran efisiensi)
  - jumlah evaluasi terpakai, waktu, dan alasan berhenti

Keluaran:
  results/compare_runs.csv    : satu baris per run
  results/compare_curves.csv  : BIC terbaik sejauh ini pada setiap 100 evaluasi (untuk grafik konvergensi)

Cara menjalankan:
    python src/compare.py                 # 30 replikasi, anggaran 5.000
    python src/compare.py --reps 10       # lebih cepat untuk percobaan
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ga import run_ga
from model import BICObjective, load_dataset
from sa import run_sa

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_DIR / "results"


def eval_to_best(history: list, n_eval_key: str = "n_eval") -> int:
    """Jumlah evaluasi ketika BIC terbaik akhir pertama kali tercapai
    (resolusi: per tingkat suhu untuk SA, per generasi untuk GA)."""
    final = history[-1]["bic_best"]
    return next(h[n_eval_key] for h in history if h["bic_best"] <= final + 1e-9)


def curve(history: list, budget: int, step: int = 100) -> list:
    """BIC terbaik sejauh ini pada grid evaluasi 0, 100, 200, ..., budget."""
    out, i, best = [], 0, history[0]["bic_best"]
    for e in range(0, budget + 1, step):
        while i < len(history) and history[i]["n_eval"] <= e:
            best = history[i]["bic_best"]
            i += 1
        out.append((e, best))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=30, help="jumlah replikasi per algoritma")
    ap.add_argument("--budget", type=int, default=5000, help="anggaran evaluasi BIC per run")
    args = ap.parse_args()

    d = load_dataset()
    k = len(d["names"])
    runs, curves = [], []
    t0 = time.perf_counter()
    for seed in range(1, args.reps + 1):
        for algo in ("SA", "GA"):
            obj = BICObjective(d["X_train"], d["y_train"])          # cache baru setiap run
            if algo == "SA":
                res = run_sa(obj, k, {"max_eval": args.budget}, seed=seed)
            else:
                res = run_ga(obj, k, {"max_eval": args.budget, "max_gen": 10_000}, seed=seed)
            runs.append({"algo": algo, "seed": seed, "bic": res["best_bic"],
                         "n_vars": int(res["best_s"].sum()), "n_eval_used": res["n_eval"],
                         "eval_to_best": eval_to_best(res["history"]),
                         "seconds": res["seconds"], "stop_reason": res["stop_reason"],
                         "solution": "".join(map(str, res["best_s"]))})
            curves += [{"algo": algo, "seed": seed, "eval": e, "bic_best": b}
                       for e, b in curve(res["history"], args.budget)]
        print(f"\r  replikasi {seed}/{args.reps} selesai ({time.perf_counter() - t0:.0f} detik)", end="", flush=True)
    print()

    df = pd.DataFrame(runs)
    bic_star = df["bic"].min()
    df["success"] = (df["bic"] - bic_star) < 1e-6
    OUT_DIR.mkdir(exist_ok=True)
    df.to_csv(OUT_DIR / "compare_runs.csv", index=False)
    pd.DataFrame(curves).to_csv(OUT_DIR / "compare_curves.csv", index=False)

    # ---------------- Ringkasan ----------------
    print(f"\nBIC terbaik dari semua run (BIC*): {bic_star:.2f}")
    print(f"Anggaran {args.budget} evaluasi per run, {args.reps} replikasi per algoritma\n")
    rows = [("Rata-rata BIC", lambda g: f"{g.bic.mean():.2f}"),
            ("Simpangan baku BIC", lambda g: f"{g.bic.std():.2f}"),
            ("BIC terbaik / terburuk", lambda g: f"{g.bic.min():.2f} / {g.bic.max():.2f}"),
            ("Tingkat keberhasilan (= BIC*)", lambda g: f"{g.success.mean():.0%}"),
            ("Rata-rata jumlah variabel", lambda g: f"{g.n_vars.mean():.1f}"),
            ("Rata-rata evaluasi s.d. BIC terbaik", lambda g: f"{g.eval_to_best.mean():.0f}"),
            ("Rata-rata evaluasi terpakai", lambda g: f"{g.n_eval_used.mean():.0f}"),
            ("Rata-rata waktu per run (detik)", lambda g: f"{g.seconds.mean():.2f}")]
    sa, ga = df[df.algo == "SA"], df[df.algo == "GA"]
    print(f"{'Ukuran':<38}{'SA':>18}{'GA':>18}")
    for label, fn in rows:
        print(f"{label:<38}{fn(sa):>18}{fn(ga):>18}")

    # Uji Mann-Whitney (dua arah)
    from scipy.stats import mannwhitneyu
    print("\nUji Mann-Whitney (dua arah, alpha = 5%):")
    for col, label in [("bic", "BIC akhir"), ("eval_to_best", "evaluasi s.d. BIC terbaik")]:
        if sa[col].nunique() == 1 and ga[col].nunique() == 1 and sa[col].iloc[0] == ga[col].iloc[0]:
            print(f"  {label}: semua run bernilai sama, tidak ada perbedaan untuk diuji")
            continue
        stat, pval = mannwhitneyu(sa[col], ga[col], alternative="two-sided")
        verdict = "berbeda signifikan" if pval < 0.05 else "tidak berbeda signifikan"
        print(f"  {label}: U = {stat:.1f}, p = {pval:.4g} -> {verdict}")
    print(f"\nTersimpan: results/compare_runs.csv dan results/compare_curves.csv "
          f"(total {time.perf_counter() - t0:.0f} detik)")


if __name__ == "__main__":
    main()
