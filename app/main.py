"""
app/main.py
Rute (URL) aplikasi web EWS + laboratorium model SA & GA (FastAPI).

Susunan berkas, dengan padanan Laravel:
  - app/core.py         data & model bersama          ~ app/Models
  - app/ews_service.py  logika peringatan dini        ~ app/Services
  - app/main.py         rute + "controller" (berkas ini) ~ routes/web.php + Controllers
  - app/templates/      tampilan (Jinja2)             ~ resources/views (Blade)

Aplikasi dibagi dua bagian:
  1. Situs EWS publik (tanpa login)  : Beranda, Sinyal & Riwayat, Indikator Pasar, Catatan periode merah,
                                       Tentang EWS, Edukasi                         -> base_public.html
  2. Laboratorium Model (wajib login): Model, SA, GA, Perbandingan, Parameter,
                                       Pembaruan Data, Panduan                     -> base.html (sidebar)
  Akun dibuat dari Terminal: python -m app.auth tambah <nama_pengguna>

Cara menjalankan (dari folder proyek):
    uvicorn app.main:app --reload
lalu buka http://127.0.0.1:8000
"""

import asyncio
import json
import math
import os
import threading
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta
from functools import lru_cache
from urllib.parse import quote
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from starlette.middleware.sessions import SessionMiddleware

from app import auth
from app.core import APP_DIR, RESULTS_DIR, evaluate_solution, get_best_solution, get_data, records
from app.ews_service import FEATURE_LABELS, get_data_terakhir, get_ews, get_market
from app.statistik import analisis_lanjut, baca_stabilitas, evaluasi_peringatan, koreksi_holm, uji_tambahan
from app.catatan import get_catatan_merah, seri_mentah
import berita
import update_data
from ga import DEFAULT_PARAMS as GA_DEFAULTS, run_ga
from sa import DEFAULT_PARAMS as SA_DEFAULTS, run_sa

# ----------------------------------------------------------------------
# Pembaruan data otomatis: setiap hari kerja pukul 17.30 WIB (setelah bursa tutup),
# selama server berjalan. Matikan dengan menjalankan server memakai EWS_AUTO_UPDATE=0.
# ----------------------------------------------------------------------
TZ = ZoneInfo("Asia/Jakarta")
UPDATE_AT = (17, 30)
AUTO_UPDATE = os.getenv("EWS_AUTO_UPDATE", "1") != "0"
SCHEDULE = {"next": None}
UPDATE_LOCK = threading.Lock()


def next_run(now: datetime) -> datetime:
    """Jadwal berikutnya: hari kerja (Senin-Jumat) pukul UPDATE_AT, waktu Jakarta."""
    t = now.replace(hour=UPDATE_AT[0], minute=UPDATE_AT[1], second=0, microsecond=0)
    if t <= now:
        t += timedelta(days=1)
    while t.weekday() >= 5:                       # 5 = Sabtu, 6 = Minggu
        t += timedelta(days=1)
    return t


def clear_caches() -> None:
    """Kosongkan cache agar semua halaman membaca dataset yang baru."""
    for f in (get_data, get_best_solution, get_ews, get_market, seri_mentah):
        f.cache_clear()


def do_update(use_api: bool, files: dict | None, source: str) -> dict:
    """Jalankan pembaruan (satu per satu, tidak bersamaan dengan run SA/GA), lalu kosongkan cache.
    Sesudahnya arsip berita GDELT diperbarui di latar belakang, karena GDELT bisa lambat (jeda antarpermintaan
    dan coba ulang saat ditolak); halaman tidak perlu menunggu, dan kegagalannya tidak memengaruhi data."""
    with UPDATE_LOCK, RUN_LOCK:
        entry = update_data.run_update(use_api=use_api, files=files, source=source)
        clear_caches()
    threading.Thread(target=berita.perbarui_aman, daemon=True).start()
    return entry


async def scheduler() -> None:
    while True:
        SCHEDULE["next"] = next_run(datetime.now(TZ))
        await asyncio.sleep((SCHEDULE["next"] - datetime.now(TZ)).total_seconds())
        try:
            await asyncio.to_thread(do_update, True, None, "jadwal otomatis")
        except Exception as e:                    # jadwal tetap berjalan walau satu pembaruan gagal
            print("Pembaruan terjadwal gagal:", e)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Dijalankan saat server mulai (sebelum yield) dan berhenti (sesudah yield)."""
    task = asyncio.create_task(scheduler()) if AUTO_UPDATE else None
    yield
    if task:
        task.cancel()


app = FastAPI(title="EWS Tekanan Pasar Keuangan Indonesia", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=APP_DIR / "static"), name="static")
# Sesi login disimpan di cookie bertanda tangan (berlaku 8 jam)
app.add_middleware(SessionMiddleware, secret_key=auth.session_secret(), session_cookie="ews_lab",
                   max_age=8 * 3600, same_site="lax")
templates = Jinja2Templates(directory=APP_DIR / "templates")

# Satu run SA/GA dijalankan bergantian (kunci), agar penghitung evaluasi
# pada objek BIC bersama tidak tercampur bila tombol ditekan dua kali.
RUN_LOCK = threading.Lock()

# Menu atas situs publik dan menu samping laboratorium
# Menu situs publik: (label, url, submenu). Grup dengan submenu tampil sebagai dropdown.
PUBLIC_NAV = [
    ("Beranda", "/", []),
    ("Pemantauan", None, [("/#kondisi", "Kondisi hari ini"), ("/sinyal", "Sinyal & Riwayat"),
                          ("/indikator", "Indikator Pasar"), ("/peristiwa", "Catatan periode merah")]),
    ("Tentang EWS", None, [("/tentang#tekanan", "Apa itu tekanan pasar"), ("/tentang#cara-kerja", "Cara kerja"),
                           ("/tentang#manfaat", "Kenapa dibutuhkan"), ("/tentang#keandalan", "Seberapa bisa diandalkan")]),
    ("Edukasi", None, [("/edukasi#simulasi", "Simulasi"), ("/edukasi#saat-waspada", "Saat status Waspada"),
                       ("/edukasi#faq", "Tanya jawab")]),
]
LAB_MENU = [
    ("Laboratorium Model", [
        ("/pantau", "Pemantauan", "pulse"),
        ("/model", "Model Peringatan", "cube"),
        ("/sa", "Simulated Annealing", "flame"),
        ("/ga", "Genetic Algorithm", "dna"),
        ("/perbandingan", "Perbandingan SA vs GA", "scale"),
        ("/parameter", "Parameter & Skenario", "sliders"),
    ]),
    ("Pengelolaan", [
        ("/data", "Pembaruan Data", "refresh"),
        ("/panduan", "Panduan", "book"),
    ]),
]


# ----------------------------------------------------------------------
# Login: halaman laboratorium memakai page_user, API laboratorium memakai api_user
# ----------------------------------------------------------------------
class LoginRequired(Exception):
    def __init__(self, path: str):
        self.path = path


@app.exception_handler(LoginRequired)
async def to_login(_request: Request, exc: LoginRequired):
    return RedirectResponse(f"/masuk?next={quote(exc.path)}", status_code=303)


def page_user(request: Request) -> str:
    """Untuk halaman: belum login -> diarahkan ke /masuk (mirip middleware 'auth' di Laravel)."""
    user = request.session.get("user")
    if not user:
        raise LoginRequired(request.url.path)
    return user


def api_user(request: Request) -> str:
    """Untuk API: belum login -> 401."""
    user = request.session.get("user")
    if not user:
        raise HTTPException(401, "Silakan masuk terlebih dahulu.")
    return user


def safe_next(path: str | None) -> str:
    """Hanya izinkan alamat di dalam aplikasi ini (mencegah pengalihan ke situs lain)."""
    return path if path and path.startswith("/") and not path.startswith("//") else "/pantau"


def waktu_pembaruan() -> str:
    """Tanggal dan jam pembaruan data terakhir untuk kepala halaman lab, misalnya "10 Des 2026, 17.05 WIB".
    Diambil dari riwayat pembaruan (data/update_log.json); bila belum ada, dari waktu ubah dataset.csv."""
    bulan = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
    try:
        log = json.loads(update_data.LOG_FILE.read_text()) if update_data.LOG_FILE.exists() else []
        t = datetime.strptime(log[0]["waktu"], "%Y-%m-%d %H:%M") if log else None
    except (ValueError, KeyError, json.JSONDecodeError):
        t = None
    if t is None:
        ds = update_data.PROJECT_DIR / "data" / "processed" / "dataset.csv"
        if not ds.exists():
            return "-"
        t = datetime.fromtimestamp(ds.stat().st_mtime)
    return f"{t.day} {bulan[t.month - 1]} {t.year}, {t:%H.%M} WIB"


def grup_aktif(path: str) -> str | None:
    """Menu header yang disorot: Beranda bila di "/", selain itu grup yang punya halaman ini
    (tautan "/tentang#cara-kerja" dihitung sebagai halaman "/tentang")."""
    for label, url, anak in PUBLIC_NAV:
        if url == path:
            return label
    for label, url, anak in PUBLIC_NAV:
        if any(u.split("#")[0] == path for u, _ in anak):
            return label
    return None


def render(request: Request, template: str, **context) -> HTMLResponse:
    """Kirim menu, pengguna, status EWS terkini, dan data halaman ke template."""
    latest = get_ews()["latest"]
    age = (date.today() - date.fromisoformat(latest["date"])).days     # umur data dalam hari kalender
    return templates.TemplateResponse(request, template, {
        "menu": LAB_MENU, "public_nav": PUBLIC_NAV, "path": request.url.path,
        "nav_aktif": grup_aktif(request.url.path),
        "user": request.session.get("user"), "status": latest, "data_age": age,
        "waktu_update": waktu_pembaruan(), **context})


@app.get("/masuk", response_class=HTMLResponse)
def halaman_masuk(request: Request, next: str | None = None):
    if request.session.get("user"):
        return RedirectResponse(safe_next(next), status_code=303)
    return render(request, "masuk.html", next=safe_next(next), error=None, no_users=not auth.has_users())


@app.post("/masuk", response_class=HTMLResponse)
async def proses_masuk(request: Request, username: str = Form(...), password: str = Form(...),
                       next: str = Form("/pantau")):
    if await asyncio.to_thread(auth.verify, username.strip(), password):
        request.session["user"] = username.strip()
        return RedirectResponse(safe_next(next), status_code=303)
    await asyncio.sleep(1)                          # perlambat tebakan kata sandi berulang
    return render(request, "masuk.html", next=safe_next(next), error="Nama pengguna atau kata sandi salah.",
                  no_users=not auth.has_users())


@app.get("/keluar")
def keluar(request: Request):
    request.session.clear()
    return RedirectResponse("/", status_code=303)


# ======================================================================
# 1. Situs EWS publik (tanpa login)
# ======================================================================
@app.get("/", response_class=HTMLResponse)
def ringkasan(request: Request):
    return render(request, "index.html", ews=get_ews(), market=get_market(), catatan=get_catatan_merah())


@app.get("/peristiwa", response_class=HTMLResponse)
def peristiwa(request: Request):
    return render(request, "peristiwa.html", ews=get_ews(), catatan=get_catatan_merah())


@app.get("/tentang", response_class=HTMLResponse)
def tentang(request: Request):
    return render(request, "tentang.html", ews=get_ews())


@app.get("/edukasi", response_class=HTMLResponse)
def edukasi(request: Request):
    return render(request, "edukasi.html", ews=get_ews())


@app.get("/sinyal", response_class=HTMLResponse)
def sinyal(request: Request):
    return render(request, "sinyal.html", ews=get_ews())


@app.get("/indikator", response_class=HTMLResponse)
def indikator(request: Request):
    return render(request, "indikator.html", market=get_market())


@app.get("/data", response_class=HTMLResponse)
def pembaruan_data(request: Request, user: str = Depends(page_user)):
    nxt = SCHEDULE["next"]
    hari = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
    label = f"{hari[nxt.weekday()]}, {nxt:%d-%m-%Y} pukul {nxt:%H.%M} WIB" if nxt else None
    return render(request, "data.html", st=update_data.status(), auto=AUTO_UPDATE, next_run=label,
                  terakhir=get_data_terakhir(30))


@app.post("/api/update")
async def api_update(user: str = Depends(api_user)):
    """Tombol "Perbarui dari API": FRED, kurs USD/IDR Bank Indonesia, dan IHSG Yahoo Finance."""
    return await asyncio.to_thread(do_update, True, None, "tombol dashboard")


@app.post("/api/upload")
async def api_upload(seri: str = Form(...), berkas: UploadFile = File(...),
                     user: str = Depends(api_user)):
    """Unggah berkas CSV Investing.com untuk IHSG atau USD/IDR."""
    if seri not in ("ihsg", "usdidr"):
        raise HTTPException(400, "Seri harus ihsg atau usdidr")
    content = await berkas.read()
    try:
        update_data.parse_investing_csv(content, seri)          # periksa format dulu
    except Exception as e:
        raise HTTPException(400, f"Berkas tidak dapat dibaca: {e}")
    return await asyncio.to_thread(do_update, False, {seri: content}, f"unggah CSV {seri}")


@app.get("/ews")
def ews_lama():
    """Alamat lama /ews diarahkan ke halaman baru."""
    return RedirectResponse("/sinyal")


# ======================================================================
# 2. Laboratorium Model (wajib login)
# ======================================================================
@lru_cache
def get_evaluasi() -> dict | None:
    """Evaluasi peringatan dini model terpilih (app/statistik.py). Dihitung sekali per server menyala."""
    f = RESULTS_DIR / "compare_runs.csv"
    if not f.exists():
        return None
    runs = pd.read_csv(f, dtype={"solution": str})
    terpilih = np.array([c == "1" for c in runs.loc[runs["bic"].idxmin(), "solution"]], dtype=int)
    return evaluasi_peringatan(get_data(), terpilih)


@lru_cache
def get_uji() -> dict | None:
    """Uji statistik tambahan: block bootstrap AUC, galat baku HAC dan VIF, uji kalibrasi (app/statistik.py),
    plus hasil kestabilan seleksi dari src/stabilitas.py bila sudah dijalankan."""
    f = RESULTS_DIR / "compare_runs.csv"
    if not f.exists():
        return None
    runs = pd.read_csv(f, dtype={"solution": str})
    terpilih = np.array([c == "1" for c in runs.loc[runs["bic"].idxmin(), "solution"]], dtype=int)
    hasil = uji_tambahan(get_data(), terpilih, label_pendek)
    hasil["stabilitas"] = baca_stabilitas(RESULTS_DIR, label_pendek)
    return hasil


@app.get("/pantau", response_class=HTMLResponse)
def pantau(request: Request, user: str = Depends(page_user)):
    """Halaman pertama laboratorium: grafik pantauan yang sama dengan Beranda situs publik."""
    return render(request, "pantau.html", ews=get_ews(), market=get_market())


@app.get("/model", response_class=HTMLResponse)
def model_peringatan(request: Request, user: str = Depends(page_user)):
    d = get_data()
    return render(request, "model.html", ews=get_ews(), best=get_best_solution(), ev=get_evaluasi(), uji=get_uji(),
                  k=d["k"], n_models=2 ** d["k"], n_train=len(d["y_train"]), n_test=len(d["y_test"]),
                  rate_train=float(d["y_train"].mean()), bic_empty=d["bic_empty"], bic_full=d["bic_full"])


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
def halaman_sa(request: Request, user: str = Depends(page_user)):
    d = get_data()                                # pastikan data sudah dimuat sebelum tombol ditekan
    return render(request, "sa.html", k=d["k"], defaults={**SA_DEFAULTS, "max_eval": 5000})


@app.post("/api/sa")
def api_sa(params: SAParams, user: str = Depends(api_user)):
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
def halaman_ga(request: Request, user: str = Depends(page_user)):
    d = get_data()
    return render(request, "ga.html", k=d["k"], defaults={**GA_DEFAULTS, "pm": 0.0, "max_eval": 5000})


@app.post("/api/ga")
def api_ga(params: GAParams, user: str = Depends(api_user)):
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
def box_stats(values) -> list[float]:
    """Lima angka untuk diagram kotak: minimum, Q1, median, Q3, maksimum."""
    return [float(v) for v in np.percentile(values, [0, 25, 50, 75, 100])]


def label_pendek(nama: str) -> str:
    """'usdidr_ret5_lag5' -> 'Perubahan kurs USD/IDR 5 hari, lag 5' (untuk grafik dan tabel)."""
    base, lag = nama.rsplit("_lag", 1)
    return FEATURE_LABELS.get(base, base) + (f", lag {lag}" if lag != "0" else "")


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

    # Analisis lanjutan: selang Wilson, uji Fisher, A12, peluang berhasil per anggaran,
    # frekuensi variabel terpilih, dan keragaman solusi (lihat app/statistik.py)
    lanjut = analisis_lanjut(runs, get_data()["names"], label_pendek)

    # Tiga uji dijalankan sekaligus (BIC, evaluasi sampai terbaik, tingkat keberhasilan), jadi p dikoreksi Holm
    # agar peluang "menemukan" perbedaan secara kebetulan tetap paling banyak 5% untuk ketiganya bersama.
    holm = koreksi_holm({"bic": tests.get("bic"), "eval_to_best": tests.get("eval_to_best"),
                         "berhasil": lanjut["berhasil"]["fisher_p"]})

    return {"summary": records(summary), "tests": tests, "holm": holm, "curves": curves, "lanjut": lanjut,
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
def halaman_perbandingan(request: Request, user: str = Depends(page_user)):
    return render(request, "perbandingan.html", data=get_comparison())


@app.get("/parameter", response_class=HTMLResponse)
def halaman_parameter(request: Request, user: str = Depends(page_user)):
    return render(request, "parameter.html", data=get_param_results())


@app.get("/panduan", response_class=HTMLResponse)
def halaman_panduan(request: Request, user: str = Depends(page_user)):
    return render(request, "panduan.html")
