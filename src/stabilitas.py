"""
stabilitas.py
Tahap tambahan: kestabilan seleksi variabel terhadap variasi DATA (stability selection).

Frekuensi variabel di halaman Perbandingan (60 run SA/GA pada data yang sama) mengukur konsistensi
ALGORITMA. Skrip ini mengukur hal lain: bila data latih sedikit berbeda, apakah variabel yang sama
tetap terpilih?

Cara kerja setiap ulangan:
  1. Data latih (2006 sampai 2019) diambil ulang dengan block bootstrap melingkar: blok berurutan
     sepanjang BLOK hari bursa, titik awal acak, sampai panjangnya sama dengan data asli.
     Blok menjaga autokorelasi data harian dan jendela target 10 hari yang tumpang tindih.
  2. GA (parameter bawaan, anggaran 5.000 evaluasi) dijalankan GA_PER_ULANGAN kali dengan seed berbeda
     pada sampel itu, lalu solusi dengan BIC terkecil disimpan. Dua run mengurangi pengaruh GA yang
     kebetulan berhenti di optimum lokal, sehingga yang terukur terutama variasi karena data.
Peluang inklusi suatu variabel = proporsi ulangan yang memilihnya.

Hasil:
  results/stabilitas_runs.csv     satu baris per ulangan (BIC, jumlah variabel, solusi biner)
  results/stabilitas_ringkas.csv  peluang inklusi per variabel, dibandingkan dengan frekuensi 60 run

Menjalankan (sekitar 4 detik per run GA; --proses membagi kerja ke beberapa inti CPU):
    python src/stabilitas.py
    python src/stabilitas.py --B 100 --blok 20 --proses 4
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
RESULTS_DIR = SRC_DIR.parent / "results"

GA_PER_ULANGAN = 2
ANGGARAN = 5000

_DATA = {}          # data latih dimuat sekali per proses


def _muat():
    if not _DATA:
        from model import load_dataset
        d = load_dataset()
        _DATA.update(X=d["X_train"], y=d["y_train"], names=d["names"])
    return _DATA


def indeks_blok(n: int, panjang: int, rng: np.random.Generator) -> np.ndarray:
    """Block bootstrap melingkar: gabungan blok berurutan sepanjang `panjang` dengan titik awal acak."""
    k = int(np.ceil(n / panjang))
    awal = rng.integers(0, n, k)
    return (awal[:, None] + np.arange(panjang)[None, :]).ravel()[:n] % n


def satu_ulangan(args) -> dict:
    """Satu ulangan bootstrap: ambil ulang data latih, jalankan GA beberapa kali, simpan solusi terbaik."""
    r, blok, seed_dasar = args
    from ga import DEFAULT_PARAMS, run_ga
    from model import BICObjective
    d = _muat()
    rng = np.random.default_rng(seed_dasar + r)
    i = indeks_blok(len(d["y"]), blok, rng)
    obj = BICObjective(d["X"][i], d["y"][i])
    p = dict(DEFAULT_PARAMS, max_eval=ANGGARAN, max_gen=10_000)
    terbaik = None
    for j in range(GA_PER_ULANGAN):
        res = run_ga(obj, d["X"].shape[1], p, seed=1000 * r + j + 1)
        if terbaik is None or res["best_bic"] < terbaik["best_bic"]:
            terbaik = res
    s = np.asarray(terbaik["best_s"], dtype=int)
    return {"ulangan": r, "bic": float(terbaik["best_bic"]), "n_vars": int(s.sum()),
            "solution": "".join(map(str, s))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=100, help="jumlah ulangan bootstrap")
    ap.add_argument("--blok", type=int, default=20, help="panjang blok bootstrap (hari bursa)")
    ap.add_argument("--proses", type=int, default=max(1, (os.cpu_count() or 2) - 1), help="jumlah proses paralel")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()

    names = _muat()["names"]
    print(f"{a.B} ulangan, blok {a.blok} hari bursa, {GA_PER_ULANGAN} run GA per ulangan, {a.proses} proses")
    t0, hasil = time.time(), []
    with ProcessPoolExecutor(max_workers=a.proses) as ex:
        for n, h in enumerate(ex.map(satu_ulangan, [(r, a.blok, a.seed) for r in range(a.B)]), 1):
            hasil.append(h)
            if n % 10 == 0 or n == a.B:
                print(f"  {n}/{a.B} selesai, {time.time() - t0:.0f} detik")

    runs = pd.DataFrame(hasil).sort_values("ulangan")
    RESULTS_DIR.mkdir(exist_ok=True)
    runs.to_csv(RESULTS_DIR / "stabilitas_runs.csv", index=False)

    # Ringkasan per variabel, dibandingkan dengan solusi terbaik dan frekuensi 60 run (konsistensi algoritma)
    M = np.array([[c == "1" for c in s] for s in runs["solution"]], dtype=int)
    ring = pd.DataFrame({"variabel": names, "peluang_inklusi": M.mean(axis=0)})
    banding = RESULTS_DIR / "compare_runs.csv"
    if banding.exists():
        cr = pd.read_csv(banding, dtype={"solution": str})
        C = np.array([[c == "1" for c in s] for s in cr["solution"]], dtype=int)
        ring["frekuensi_60_run"] = C.mean(axis=0)
        ring["di_terbaik"] = [c == "1" for c in cr.loc[cr["bic"].idxmin(), "solution"]]
    ring.sort_values("peluang_inklusi", ascending=False).to_csv(RESULTS_DIR / "stabilitas_ringkas.csv", index=False)

    print(f"Selesai dalam {time.time() - t0:.0f} detik.")
    print(f"Jumlah variabel per ulangan: median {runs.n_vars.median():.0f}, rentang {runs.n_vars.min()} sampai {runs.n_vars.max()}")
    print(f"Variabel dengan peluang inklusi >= 80%: {(ring.peluang_inklusi >= 0.8).sum()}, "
          f"<= 20%: {(ring.peluang_inklusi <= 0.2).sum()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
