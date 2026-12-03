"""
app/main.py
Tahap 9: dashboard web (FastAPI).

Padanan dengan Laravel:
  - @app.get("/")            ~ Route::get('/', ...) di routes/web.php
  - fungsi di bawah decorator ~ method controller
  - templates/*.html (Jinja2) ~ resources/views/*.blade.php
  - {% extends "base.html" %} ~ @extends('layouts.app')

Cara menjalankan (dari folder proyek):
    uvicorn app.main:app --reload
lalu buka http://127.0.0.1:8000
"""

import json
import math
import sys
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

PROJECT_DIR = Path(__file__).resolve().parent.parent
APP_DIR = PROJECT_DIR / "app"
RESULTS_DIR = PROJECT_DIR / "results"
sys.path.insert(0, str(PROJECT_DIR / "src"))     # agar modul di src/ (model, sa, ga) bisa diimpor
from model import (DATA_FILE, BICObjective, auc, choose_cutoff,  # noqa: E402
                   classify_metrics, fit_logit, load_dataset, predict_proba)
from ga import DEFAULT_PARAMS as GA_DEFAULTS, run_ga  # noqa: E402
from sa import DEFAULT_PARAMS as SA_DEFAULTS, run_sa  # noqa: E402

HORIZON_DAYS = 10    # sama dengan HORIZON di prepare_data.py: target = tekanan dalam 10 hari bursa ke depan

app = FastAPI(title="Dashboard SA & GA - Seleksi Variabel EWS")
app.mount("/static", StaticFiles(directory=APP_DIR / "static"), name="static")
templates = Jinja2Templates(directory=APP_DIR / "templates")


# ----------------------------------------------------------------------
# Data dimuat SEKALI lalu disimpan di memori (lru_cache), agar setiap
# halaman tidak membaca ulang CSV -> aplikasi tetap cepat saat demo.
# ----------------------------------------------------------------------
@lru_cache
def get_data() -> dict:
    d = load_dataset()
    k = len(d["names"])
    obj = BICObjective(d["X_train"], d["y_train"])
    d["k"] = k
    d["bic_empty"] = obj(np.zeros(k, dtype=int))
    d["bic_full"] = obj(np.ones(k, dtype=int))
    d["objective"] = obj                          # dipakai lagi oleh halaman SA/GA (cache BIC)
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
    (cara yang sama dengan sa.py/ga.py: ambang alarm dipilih di data latih)."""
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


# Satu run SA/GA dijalankan bergantian (kunci), agar penghitung evaluasi
# pada objek BIC bersama tidak tercampur bila tombol ditekan dua kali.
RUN_LOCK = threading.Lock()


# Menu navigasi: (alamat, label). Halaman yang belum dibuat ditandai 'siap=False'.
MENU = [
    ("/", "Beranda", True),
    ("/sa", "Simulated Annealing", True),
    ("/ga", "Genetic Algorithm", True),
    ("/perbandingan", "Perbandingan", True),
    ("/parameter", "Parameter & Skenario", True),
    ("/ews", "Hasil EWS", True),
    ("/panduan", "Panduan", True),
]


def render(request: Request, template: str, **context) -> HTMLResponse:
    """Pembantu kecil: kirim menu + data halaman ke template (mirip view('...', [...]) di Laravel)."""
    return templates.TemplateResponse(request, template, {"menu": MENU, "path": request.url.path, **context})


# ======================================================================
# Halaman
# ======================================================================
@app.get("/", response_class=HTMLResponse)
def beranda(request: Request):
    d = get_data()
    return render(
        request, "index.html",
        k=d["k"],
        n_models=2 ** d["k"],
        n_train=len(d["y_train"]), n_test=len(d["y_test"]),
        rate_train=float(d["y_train"].mean()),
        bic_empty=d["bic_empty"], bic_full=d["bic_full"],
        best=get_best_solution(),
    )


# ----------------------------------------------------------------------
# Simulated Annealing
# ----------------------------------------------------------------------
class SAParams(BaseModel):
    """Parameter dari formulir. Field(...) membatasi nilai yang boleh dikirim
    (mirip aturan validasi $request->validate([...]) di Laravel)."""
    init: str = Field("acak", pattern="^(acak|kosong|penuh)$")
    alpha: float = Field(0.95, ge=0.5, le=0.999)
    L: int = Field(50, ge=1, le=500)
    p0: float = Field(0.8, gt=0.0, lt=1.0)
    tmin_ratio: float = Field(1e-4, gt=0.0, lt=1.0)
    max_eval: int = Field(5000, ge=100, le=20_000)
    stagnation: int = Field(100, ge=5, le=1000)
    seed: int = Field(1, ge=0, le=1_000_000)


@app.get("/sa", response_class=HTMLResponse)
def halaman_sa(request: Request):
    d = get_data()                                # pastikan data sudah dimuat sebelum tombol ditekan
    return render(request, "sa.html", k=d["k"], defaults={**SA_DEFAULTS, "max_eval": 5000})


@app.post("/api/sa")
def api_sa(params: SAParams):
    """Jalankan SA sekali dengan parameter dari formulir, kembalikan hasil dalam JSON
    (mirip return response()->json([...]) di Laravel)."""
    d = get_data()
    with RUN_LOCK:
        cached_before = len(d["objective"].cache)
        res = run_sa(d["objective"], d["k"], params.model_dump(exclude={"seed"}), seed=params.seed)
        new_models = len(d["objective"].cache) - cached_before
    levels_needed = math.ceil(math.log(params.tmin_ratio) / math.log(params.alpha))
    return {
        "best_bic": res["best_bic"], "n_eval": res["n_eval"], "T0": res["T0"],
        "levels": res["levels"], "stop_reason": res["stop_reason"], "seconds": res["seconds"],
        "new_models": new_models,      # model yang benar-benar diestimasi (sisanya diambil dari cache)
        "schedule_length": levels_needed * params.L,   # evaluasi yang dibutuhkan untuk mendingin penuh
        "bic_full": d["bic_full"], "bic_empty": d["bic_empty"],
        "history": [{key: float(v) for key, v in row.items()} for row in res["history"]],
        "evaluation": evaluate_solution(res["best_s"]),
    }


# ----------------------------------------------------------------------
# Genetic Algorithm
# ----------------------------------------------------------------------
class GAParams(BaseModel):
    init: str = Field("acak", pattern="^(acak|kosong|penuh)$")
    pop_size: int = Field(50, ge=4, le=500)
    pc: float = Field(0.9, ge=0.0, le=1.0)
    pm: float = Field(0.0, ge=0.0, le=0.5)        # 0 = otomatis 1/k
    selection: str = Field("turnamen", pattern="^(turnamen|peringkat)$")
    tournament_k: int = Field(3, ge=2, le=10)
    crossover: str = Field("satu", pattern="^(satu|dua|seragam)$")
    elite: int = Field(2, ge=0, le=20)
    stagnation: int = Field(50, ge=5, le=1000)
    max_eval: int = Field(5000, ge=100, le=20_000)
    seed: int = Field(1, ge=0, le=1_000_000)


@app.get("/ga", response_class=HTMLResponse)
def halaman_ga(request: Request):
    d = get_data()
    return render(request, "ga.html", k=d["k"], defaults={**GA_DEFAULTS, "pm": 0.0, "max_eval": 5000})


@app.post("/api/ga")
def api_ga(params: GAParams):
    """Jalankan GA sekali. Generasi maksimum dibuat sangat besar agar GA berhenti
    karena anggaran evaluasi atau stagnasi (sama seperti pada tahap perbandingan)."""
    d = get_data()
    p = params.model_dump(exclude={"seed"})
    p["pm"] = p["pm"] or None                     # None -> ga.py memakai 1/k
    p["max_gen"] = 10_000
    with RUN_LOCK:
        cached_before = len(d["objective"].cache)
        res = run_ga(d["objective"], d["k"], p, seed=params.seed)
        new_models = len(d["objective"].cache) - cached_before
    return {
        "best_bic": res["best_bic"], "n_eval": res["n_eval"], "generations": res["generations"],
        "pm": res["params"]["pm"], "stop_reason": res["stop_reason"], "seconds": res["seconds"],
        "new_models": new_models,
        "history": [{key: float(v) for key, v in row.items()} for row in res["history"]],
        "evaluation": evaluate_solution(res["best_s"]),
    }


# ----------------------------------------------------------------------
# Hasil tersimpan (tahap 6-8): dibaca dari results/*.csv, tidak dihitung ulang
# ----------------------------------------------------------------------
def records(df: pd.DataFrame) -> list[dict]:
    """DataFrame -> list of dict yang aman untuk JSON (angka numpy diubah ke angka biasa)."""
    return json.loads(df.to_json(orient="records"))


def box_stats(values) -> list[float]:
    """Lima angka untuk diagram kotak: minimum, Q1, median, Q3, maksimum."""
    return [float(v) for v in np.percentile(values, [0, 25, 50, 75, 100])]


@lru_cache
def get_comparison() -> dict | None:
    runs_file, curves_file = RESULTS_DIR / "compare_runs.csv", RESULTS_DIR / "compare_curves.csv"
    if not runs_file.exists():
        return None
    runs = pd.read_csv(runs_file, dtype={"solution": str})
    summary = (runs.groupby("algo")
                   .agg(rata_bic=("bic", "mean"), sd_bic=("bic", "std"), terburuk=("bic", "max"),
                        keberhasilan=("success", "mean"), jumlah_variabel=("n_vars", "mean"),
                        eval_ke_terbaik=("eval_to_best", "mean"), eval_terpakai=("n_eval_used", "mean"),
                        detik=("seconds", "mean"), replikasi=("seed", "count"))
                   .reset_index())

    # Uji Mann-Whitney dua sisi (sama dengan compare.py)
    tests = {}
    try:
        from scipy.stats import mannwhitneyu
        for col in ["bic", "eval_to_best"]:
            a, b = runs.loc[runs.algo == "SA", col], runs.loc[runs.algo == "GA", col]
            tests[col] = float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
    except ImportError:
        pass

    # Kurva konvergensi: rata-rata dan pita persentil 10-90 dari semua replikasi
    curves = {}
    if curves_file.exists():
        cv = pd.read_csv(curves_file)
        for algo, g in cv.groupby("algo"):
            agg = g.groupby("eval")["bic_best"].agg(
                mean="mean", lo=lambda s: s.quantile(0.1), hi=lambda s: s.quantile(0.9)).reset_index()
            curves[algo] = records(agg)

    return {"summary": records(summary), "tests": tests, "curves": curves,
            "bic_star": float(runs["bic"].min()),
            "box_eval": {a: box_stats(g["eval_to_best"]) for a, g in runs.groupby("algo")},
            "box_bic": {a: box_stats(g["bic"]) for a, g in runs.groupby("algo")}}


@lru_cache
def get_param_results() -> dict:
    out = {}
    for name in ["param_summary", "scenario_sim_summary", "scenario_budget_summary"]:
        f = RESULTS_DIR / f"{name}.csv"
        out[name] = records(pd.read_csv(f, dtype={"value": str})) if f.exists() else []
    return out


@app.get("/perbandingan", response_class=HTMLResponse)
def halaman_perbandingan(request: Request):
    return render(request, "perbandingan.html", data=get_comparison())


@app.get("/parameter", response_class=HTMLResponse)
def halaman_parameter(request: Request):
    return render(request, "parameter.html", data=get_param_results())


# ----------------------------------------------------------------------
# Hasil EWS: model terpilih SA/GA dipakai sebagai sistem peringatan dini
# ----------------------------------------------------------------------
def fit_and_score(cols: np.ndarray) -> dict:
    """Estimasi logit di data latih dengan kolom terpilih, lalu hitung peluang & metrik."""
    d = get_data()
    beta, _ = fit_logit(d["X_train"][:, cols], d["y_train"])
    p_tr = predict_proba(beta, d["X_train"][:, cols])
    p_te = predict_proba(beta, d["X_test"][:, cols])
    p_new = predict_proba(beta, d["X_latest"][:, cols])
    c = choose_cutoff(d["y_train"], p_tr)
    m = classify_metrics(d["y_test"], p_te, c)
    return {"beta": beta, "p_test": p_te, "p_latest": p_new, "cutoff": c, "n_vars": len(cols),
            "auc_train": auc(d["y_train"], p_tr), "auc_test": auc(d["y_test"], p_te),
            **{key: float(v) for key, v in m.items()}}


def stress_episodes(stress: np.ndarray, alarm: np.ndarray, dates, gap: int = 20) -> list[dict]:
    """Kelompokkan hari tekanan menjadi episode (jeda > gap hari bursa = episode baru), lalu cek
    apakah ada alarm dalam HORIZON_DAYS hari bursa SEBELUM episode dimulai (peringatan dini)."""
    pos = np.flatnonzero(stress == 1)
    if len(pos) == 0:
        return []
    groups, start = [], pos[0]
    for a, b in zip(pos[:-1], pos[1:]):
        if b - a > gap:
            groups.append((start, a)); start = b
    groups.append((start, pos[-1]))
    out = []
    for s, e in groups:
        window = np.flatnonzero(alarm[max(0, s - HORIZON_DAYS):s])
        lead = int(min(s, HORIZON_DAYS) - window[0]) if len(window) else 0
        out.append({"mulai": str(dates[s].date()), "selesai": str(dates[e].date()),
                    "hari_tekanan": int(stress[s:e + 1].sum()),
                    "terdeteksi": bool(len(window)), "hari_lebih_awal": lead})
    return out


@lru_cache
def get_ews() -> dict:
    d = get_data()
    df = pd.read_csv(DATA_FILE, parse_dates=["date"], index_col="date")
    best = get_best_solution()
    names = d["names"]
    sel = np.array([names.index(v) for v in best["variables"]]) if best else np.arange(d["k"])
    chosen, full = fit_and_score(sel), fit_and_score(np.arange(d["k"]))

    stress_test = df.loc[d["dates_test"], "stress"].to_numpy()
    alarm = chosen["p_test"] >= chosen["cutoff"]
    episodes = stress_episodes(stress_test, alarm, d["dates_test"])

    coefs = sorted(({"variabel": names[j], "beta": float(b)} for j, b in zip(sel, chosen["beta"][1:])),
                   key=lambda r: abs(r["beta"]), reverse=True)
    p_last = float(chosen["p_latest"][-1])
    metric_keys = ["n_vars", "auc_train", "auc_test", "cutoff", "sensitivitas", "spesifisitas", "presisi"]
    return {
        "from_search": best is not None,
        "metrics": {"terpilih": {k: float(chosen[k]) for k in metric_keys},
                    "penuh": {k: float(full[k]) for k in metric_keys}},
        "series": {"dates": [str(x.date()) for x in d["dates_test"]] + [str(x.date()) for x in d["dates_latest"]],
                   "p": [float(v) for v in np.concatenate([chosen["p_test"], chosen["p_latest"]])],
                   "stress": [int(v) for v in df.loc[d["dates_test"], "stress"]] + [int(v) for v in df.loc[d["dates_latest"], "stress"]],
                   "n_test": len(d["dates_test"])},
        "coefs": coefs, "episodes": episodes,
        "latest": {"date": str(d["dates_latest"][-1].date()), "p": p_last, "cutoff": chosen["cutoff"],
                   "alarm": p_last >= chosen["cutoff"],
                   "recent": [{"date": str(x.date()), "p": float(v)} for x, v in zip(d["dates_latest"], chosen["p_latest"])]},
        "horizon": HORIZON_DAYS,
    }


@app.get("/ews", response_class=HTMLResponse)
def halaman_ews(request: Request):
    return render(request, "ews.html", data=get_ews())


@app.get("/panduan", response_class=HTMLResponse)
def halaman_panduan(request: Request):
    return render(request, "panduan.html")
