"""
ga.py
Tahap 5: Genetic Algorithm (GA) untuk seleksi variabel regresi logistik.

Representasi : kromosom = vektor biner s (1 gen per kandidat variabel, 1 = masuk model).
Fitness      : BIC(s) dari model logit -> makin kecil makin baik.
Alur GA      :
  1. Populasi awal N kromosom (acak; opsional ditambah 1 individu heuristik).
  2. Ulangi setiap generasi:
       - elitisme: sejumlah individu terbaik langsung dibawa ke generasi berikutnya
       - seleksi orang tua (turnamen atau roda rolet berbasis peringkat)
       - pindah silang dengan peluang pc (satu titik / dua titik / seragam)
       - mutasi: setiap gen dibalik dengan peluang pm
  3. Berhenti bila: (a) generasi maksimum, (b) BIC terbaik tidak membaik selama
     sejumlah generasi, atau (c) anggaran evaluasi habis.

Cara menjalankan (satu kali run dengan parameter bawaan):
    python src/ga.py
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))   # agar model.py selalu ditemukan
from model import (BICObjective, auc, choose_cutoff, classify_metrics, fit_logit,
                   load_dataset, predict_proba)

# Parameter bawaan GA (nilai-nilai ini nanti divariasikan pada analisis parameter)
DEFAULT_PARAMS = {
    "init": "acak",          # "acak", atau "kosong"/"penuh" = 1 individu heuristik + sisanya acak
    "pop_size": 50,          # ukuran populasi N
    "max_gen": 200,          # generasi maksimum
    "pc": 0.9,               # peluang pindah silang
    "pm": None,              # peluang mutasi per gen; None = 1 / jumlah variabel
    "selection": "turnamen", # "turnamen" atau "peringkat" (roda rolet berbasis peringkat)
    "tournament_k": 3,       # ukuran turnamen
    "crossover": "satu",     # "satu" (satu titik), "dua" (dua titik), "seragam"
    "elite": 2,              # jumlah individu elit
    "stagnation": 50,        # berhenti bila tidak membaik selama sekian generasi
    "max_eval": 10_000,      # batas jumlah evaluasi BIC
}


def crossover(a: np.ndarray, b: np.ndarray, kind: str, rng: np.random.Generator):
    """Hasilkan dua anak dari dua orang tua."""
    k = len(a)
    c1, c2 = a.copy(), b.copy()
    if kind == "seragam":                       # tiap gen dipertukarkan dengan peluang 0,5
        mask = rng.random(k) < 0.5
        c1[mask], c2[mask] = b[mask], a[mask]
    else:
        i = rng.integers(1, k)
        j = k if kind == "satu" else rng.integers(1, k)
        i, j = min(i, j), max(i, j)
        c1[i:j], c2[i:j] = b[i:j], a[i:j]       # tukar potongan gen di antara titik potong
    return c1, c2


def run_ga(objective: BICObjective, k: int, params: dict | None = None, seed: int = 1) -> dict:
    """Jalankan GA sekali. Mengembalikan solusi terbaik beserta riwayat untuk grafik."""
    p = {**DEFAULT_PARAMS, **(params or {})}
    pm = p["pm"] if p["pm"] is not None else 1.0 / k
    N, elite = p["pop_size"], min(p["elite"], p["pop_size"] - 1)
    rng = np.random.default_rng(seed)
    start_eval = objective.n_eval
    used = lambda: objective.n_eval - start_eval
    t_start = time.perf_counter()

    # 1. Populasi awal
    pop = rng.integers(0, 2, (N, k))
    if p["init"] == "kosong":
        pop[0] = 0
    elif p["init"] == "penuh":
        pop[0] = 1
    fit = np.array([objective(ind) for ind in pop])

    history, gen, stagnant, best_f, reason = [], 0, 0, np.inf, ""
    while True:
        order = np.argsort(fit)                  # urutkan: BIC terkecil di depan
        pop, fit = pop[order], fit[order]
        if fit[0] < best_f - 1e-9:
            best_f, stagnant = fit[0], 0
        elif gen > 0:
            stagnant += 1
        diversity = float(np.mean(pop.std(axis=0)))   # 0 = semua kromosom sama
        history.append({"generation": gen, "n_eval": used(), "bic_best": fit[0],
                        "bic_mean": float(fit.mean()), "diversity": diversity})

        # 3. Kriteria berhenti
        if gen >= p["max_gen"]:
            reason = f"mencapai generasi maksimum ({p['max_gen']})"
            break
        if stagnant >= p["stagnation"]:
            reason = f"BIC terbaik tidak membaik selama {p['stagnation']} generasi"
            break
        if used() >= p["max_eval"]:
            reason = f"anggaran evaluasi habis ({p['max_eval']})"
            break

        # Seleksi orang tua
        if p["selection"] == "peringkat":       # individu peringkat ke-i berbobot N - i
            w = np.arange(N, 0, -1, dtype=float)
            probs = w / w.sum()
            select = lambda: pop[rng.choice(N, p=probs)]
        else:                                    # turnamen: ambil k acak, pilih BIC terkecil
            select = lambda: pop[min(rng.choice(N, p["tournament_k"], replace=False))]

        # 2. Bentuk generasi baru
        new_pop, new_fit = [pop[i].copy() for i in range(elite)], list(fit[:elite])
        while len(new_pop) < N and used() < p["max_eval"]:
            a, b = select(), select()
            c1, c2 = crossover(a, b, p["crossover"], rng) if rng.random() < p["pc"] else (a.copy(), b.copy())
            for child in (c1, c2):
                flip = rng.random(k) < pm        # mutasi: balik gen dengan peluang pm
                child[flip] = 1 - child[flip]
                if len(new_pop) < N and used() < p["max_eval"]:
                    new_pop.append(child)
                    new_fit.append(objective(child))
        while len(new_pop) < N:                  # anggaran habis di tengah generasi
            new_pop.append(pop[len(new_pop)].copy())
            new_fit.append(fit[len(new_fit)])
        pop, fit = np.array(new_pop), np.array(new_fit)
        gen += 1

    return {"best_s": pop[0], "best_bic": float(fit[0]), "n_eval": used(), "generations": gen,
            "stop_reason": reason, "history": history,
            "seconds": time.perf_counter() - t_start, "params": {**p, "pm": pm}, "seed": seed}


def main() -> None:
    d = load_dataset()
    k = len(d["names"])
    obj = BICObjective(d["X_train"], d["y_train"])
    res = run_ga(obj, k, seed=1)

    chosen = [d["names"][j] for j in np.flatnonzero(res["best_s"])]
    print(f"GA selesai dalam {res['seconds']:.1f} detik | {res['n_eval']} evaluasi | {res['generations']} generasi")
    print(f"pm = {res['params']['pm']:.4f} | berhenti karena: {res['stop_reason']}")
    print(f"BIC terbaik: {res['best_bic']:.2f}  (model penuh: {obj(np.ones(k, dtype=int)):.2f})")
    print(f"Variabel terpilih ({len(chosen)} dari {k}):")
    for name in chosen:
        print(f"  - {name}")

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
    print("\nRingkasan konvergensi (setiap ~10% generasi):")
    print("  generasi  evaluasi   BIC terbaik   BIC rata-rata   keragaman")
    for row in [h[i] for i in sorted(set(range(0, len(h), max(1, len(h) // 10))) | {len(h) - 1})]:
        print(f"  {row['generation']:>8} {row['n_eval']:>9} {row['bic_best']:>13.2f} "
              f"{row['bic_mean']:>15.2f} {row['diversity']:>11.3f}")


if __name__ == "__main__":
    main()
