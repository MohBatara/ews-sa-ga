"""
sa.py
Tahap 4: Simulated Annealing (SA) untuk seleksi variabel regresi logistik.

Masalah  : cari vektor biner s (1 = variabel masuk model) yang meminimumkan BIC(s).
Alur SA  :
  1. Solusi awal s0 (acak / model kosong / model penuh), hitung BIC(s0).
  2. Tentukan suhu awal T0 (otomatis: langkah memburuk diterima dengan peluang p0).
  3. Pada setiap tingkat suhu, ulangi L kali:
       - tetangga s' = s dengan satu bit dibalik (tambah/keluarkan satu variabel)
       - delta = BIC(s') - BIC(s)
       - terima s' bila delta <= 0, atau dengan peluang exp(-delta / T)  (kriteria Metropolis)
  4. Turunkan suhu: T <- alpha * T  (pendinginan geometrik).
  5. Berhenti bila salah satu kriteria terpenuhi:
       (a) T <= T_min, (b) jumlah evaluasi mencapai batas, (c) BIC terbaik tidak membaik
       selama sejumlah tingkat suhu berturut-turut.

Cara menjalankan (satu kali run dengan parameter bawaan):
    python src/sa.py
"""

import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))   # agar model.py di folder yang sama selalu ditemukan
from model import (BICObjective, auc, choose_cutoff, classify_metrics, fit_logit,
                   load_dataset, predict_proba)

# Parameter bawaan SA (nilai-nilai ini nanti divariasikan pada analisis parameter)
DEFAULT_PARAMS = {
    "init": "acak",       # solusi awal: "acak", "kosong", atau "penuh"
    "p0": 0.8,            # peluang menerima langkah memburuk di awal (penentu T0 otomatis)
    "T0": None,           # isi angka untuk T0 manual; None = otomatis dari p0
    "alpha": 0.95,        # laju pendinginan geometrik
    "L": 50,              # iterasi per tingkat suhu
    "tmin_ratio": 1e-4,   # T_min = tmin_ratio * T0
    "max_eval": 10_000,   # batas jumlah evaluasi BIC
    "stagnation": 100,    # berhenti bila tidak membaik selama sekian tingkat suhu
}


def initial_solution(kind: str, k: int, rng: np.random.Generator) -> np.ndarray:
    if kind == "kosong":
        return np.zeros(k, dtype=int)
    if kind == "penuh":
        return np.ones(k, dtype=int)
    return rng.integers(0, 2, k)


def neighbor(s: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Balik satu bit acak: menambah atau mengeluarkan satu variabel."""
    t = s.copy()
    j = rng.integers(len(s))
    t[j] = 1 - t[j]
    return t


def run_sa(objective: BICObjective, k: int, params: dict | None = None, seed: int = 1) -> dict:
    """Jalankan SA sekali. Mengembalikan solusi terbaik beserta riwayat untuk grafik."""
    p = {**DEFAULT_PARAMS, **(params or {})}
    rng = np.random.default_rng(seed)
    start_eval = objective.n_eval
    used = lambda: objective.n_eval - start_eval          # evaluasi yang dipakai run ini
    t_start = time.perf_counter()

    s = initial_solution(p["init"], k, rng)
    f = objective(s)
    best_s, best_f = s.copy(), f

    # Suhu awal otomatis: T0 = -(rata-rata kenaikan BIC) / ln(p0)
    if p["T0"] is None:
        ups = [d for d in (objective(neighbor(s, rng)) - f for _ in range(60)) if d > 0]
        T0 = -(np.mean(ups) if ups else 1.0) / math.log(p["p0"])
    else:
        T0 = float(p["T0"])
    T, T_min = T0, T0 * p["tmin_ratio"]

    history, level, stagnant, reason = [], 0, 0, ""
    while True:
        accepted, improved = 0, False
        for _ in range(p["L"]):
            if used() >= p["max_eval"]:
                break
            cand = neighbor(s, rng)
            fc = objective(cand)
            delta = fc - f
            if delta <= 0 or rng.random() < math.exp(-delta / T):   # kriteria Metropolis
                s, f = cand, fc
                accepted += 1
                if f < best_f - 1e-9:
                    best_s, best_f, improved = s.copy(), f, True
        history.append({"level": level, "n_eval": used(), "T": T, "bic_current": f,
                        "bic_best": best_f, "acceptance": accepted / p["L"]})
        stagnant = 0 if improved else stagnant + 1
        level += 1

        # Kriteria berhenti
        if used() >= p["max_eval"]:
            reason = f"jumlah evaluasi mencapai batas ({p['max_eval']})"
            break
        if stagnant >= p["stagnation"]:
            reason = f"BIC terbaik tidak membaik selama {p['stagnation']} tingkat suhu"
            break
        T *= p["alpha"]                                         # pendinginan geometrik
        if T <= T_min:
            reason = f"suhu mencapai T_min ({T_min:.4g})"
            break

    return {"best_s": best_s, "best_bic": best_f, "n_eval": used(), "T0": T0,
            "levels": level, "stop_reason": reason, "history": history,
            "seconds": time.perf_counter() - t_start, "params": p, "seed": seed}


def main() -> None:
    d = load_dataset()
    k = len(d["names"])
    obj = BICObjective(d["X_train"], d["y_train"])
    res = run_sa(obj, k, seed=1)

    chosen = [d["names"][j] for j in np.flatnonzero(res["best_s"])]
    print(f"SA selesai dalam {res['seconds']:.1f} detik | {res['n_eval']} evaluasi | {res['levels']} tingkat suhu")
    print(f"T0 = {res['T0']:.2f} | berhenti karena: {res['stop_reason']}")
    print(f"BIC terbaik: {res['best_bic']:.2f}  (model penuh: {obj(np.ones(k, dtype=int)):.2f})")
    print(f"Variabel terpilih ({len(chosen)} dari {k}):")
    for name in chosen:
        print(f"  - {name}")

    # Evaluasi model terpilih di data uji (cara yang sama dengan model pembanding)
    idx = np.flatnonzero(res["best_s"])
    beta, _ = fit_logit(d["X_train"][:, idx], d["y_train"])
    p_tr = predict_proba(beta, d["X_train"][:, idx])
    p_te = predict_proba(beta, d["X_test"][:, idx])
    c = choose_cutoff(d["y_train"], p_tr)
    m = classify_metrics(d["y_test"], p_te, c)
    print(f"\nAUC latih: {auc(d['y_train'], p_tr):.3f} | AUC uji: {auc(d['y_test'], p_te):.3f}")
    print(f"Di data uji -> sensitivitas {m['sensitivitas']:.1%} | spesifisitas {m['spesifisitas']:.1%} "
          f"| presisi {m['presisi']:.1%}")

    h = res["history"]
    print("\nRingkasan konvergensi (setiap ~10% tingkat suhu):")
    print("  tingkat  evaluasi        T   BIC saat ini   BIC terbaik   penerimaan")
    for row in [h[i] for i in sorted(set(range(0, len(h), max(1, len(h) // 10))) | {len(h) - 1})]:
        print(f"  {row['level']:>7} {row['n_eval']:>9} {row['T']:>8.3f} {row['bic_current']:>14.2f} "
              f"{row['bic_best']:>13.2f} {row['acceptance']:>11.0%}")


if __name__ == "__main__":
    main()
