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

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

PROJECT_DIR = Path(__file__).resolve().parent.parent
APP_DIR = PROJECT_DIR / "app"
RESULTS_DIR = PROJECT_DIR / "results"
sys.path.insert(0, str(PROJECT_DIR / "src"))     # agar modul di src/ (model, sa, ga) bisa diimpor
from model import BICObjective, load_dataset     # noqa: E402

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


# Menu navigasi: (alamat, label). Halaman yang belum dibuat ditandai 'siap=False'.
MENU = [
    ("/", "Beranda", True),
    ("/sa", "Simulated Annealing", False),
    ("/ga", "Genetic Algorithm", False),
    ("/perbandingan", "Perbandingan", False),
    ("/parameter", "Analisis Parameter", False),
    ("/ews", "Hasil EWS", False),
    ("/panduan", "Panduan", False),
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
