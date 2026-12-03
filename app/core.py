"""
app/core.py
Data dan model yang dipakai bersama oleh semua halaman (mirip "Model" di Laravel).

Semua fungsi berawalan @lru_cache hanya dijalankan SEKALI, lalu hasilnya disimpan di memori,
sehingga setiap halaman terbuka cepat. Bila data atau hasil eksperimen diperbarui, jalankan ulang server.
"""

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
APP_DIR = PROJECT_DIR / "app"
RESULTS_DIR = PROJECT_DIR / "results"
RAW_DIR = PROJECT_DIR / "data" / "raw"
sys.path.insert(0, str(PROJECT_DIR / "src"))     # agar modul di src/ (model, sa, ga) bisa diimpor

from model import (DATA_FILE, BICObjective, auc, choose_cutoff,  # noqa: E402
                   classify_metrics, fit_logit, load_dataset, predict_proba)

HORIZON_DAYS = 10    # sama dengan HORIZON di prepare_data.py: target = tekanan dalam 10 hari bursa ke depan


def records(df: pd.DataFrame) -> list[dict]:
    """DataFrame -> list of dict yang aman untuk JSON (angka numpy diubah ke angka biasa)."""
    return json.loads(df.to_json(orient="records"))


@lru_cache
def get_data() -> dict:
    """Dataset terstandardisasi + objek BIC bersama (cache BIC dipakai halaman SA/GA)."""
    d = load_dataset()
    k = len(d["names"])
    obj = BICObjective(d["X_train"], d["y_train"])
    d["k"] = k
    d["bic_empty"] = obj(np.zeros(k, dtype=int))
    d["bic_full"] = obj(np.ones(k, dtype=int))
    d["objective"] = obj
    d["frame"] = pd.read_csv(DATA_FILE, parse_dates=["date"], index_col="date")   # termasuk itp & stress
    return d


@lru_cache
def get_best_solution() -> dict | None:
    """Solusi terbaik dari tahap perbandingan (results/compare_runs.csv), bila sudah ada."""
    f = RESULTS_DIR / "compare_runs.csv"
    if not f.exists():
        return None
    runs = pd.read_csv(f, dtype={"solution": str})
    best = runs.loc[runs["bic"].idxmin()]
    names = get_data()["names"]
    chosen = [names[j] for j, bit in enumerate(best["solution"]) if bit == "1"]
    return {"bic": float(best["bic"]), "variables": chosen,
            "n_runs": len(runs), "success_rate": float(runs["success"].mean())}


def evaluate_solution(s: np.ndarray) -> dict:
    """Estimasi ulang logit dengan variabel terpilih, lalu ukur kinerjanya di data uji
    (ambang alarm dipilih di data latih, sama seperti sa.py/ga.py)."""
    d = get_data()
    idx = np.flatnonzero(s)
    beta, _ = fit_logit(d["X_train"][:, idx], d["y_train"])
    p_tr = predict_proba(beta, d["X_train"][:, idx])
    p_te = predict_proba(beta, d["X_test"][:, idx])
    c = choose_cutoff(d["y_train"], p_tr)
    m = classify_metrics(d["y_test"], p_te, c)
    return {"variables": [d["names"][j] for j in idx],
            "auc_train": auc(d["y_train"], p_tr), "auc_test": auc(d["y_test"], p_te),
            "cutoff": c, **{key: float(v) for key, v in m.items()}}
