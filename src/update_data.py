"""
update_data.py
Tahap 11: memperbarui data EWS setiap hari.

Sumber data:
  - VIX, indeks dolar AS, yield AS 10 th, Brent : FRED API (kunci FRED_API_KEY di berkas .env)
  - Kurs USD/IDR : Frankfurter API, penyedia Bank Indonesia (gratis, tanpa kunci).
                   Hanya hari SETELAH data terakhir yang ditambahkan; riwayat lama tidak diubah.
  - IHSG         : unggah berkas CSV Investing.com (tidak ada API IHSG gratis yang resmi).
                   Berkas CSV USD/IDR dari Investing.com juga bisa diunggah dengan cara yang sama.

Setelah data mentah diperbarui, dataset dibangun ulang dengan prepare_data.py.
Model (variabel terpilih & koefisien) TIDAK diestimasi ulang: model tetap memakai data latih 2006-2019,
yang berubah hanya data terbaru dan peluang tekanannya.

Cara menjalankan dari Terminal:
    python src/update_data.py                                   # FRED + USD/IDR dari API
    python src/update_data.py --ihsg ~/Downloads/ihsg.csv       # ditambah IHSG dari CSV Investing.com
    python src/update_data.py --no-api --ihsg ~/Downloads/ihsg.csv
"""

import argparse
import contextlib
import io
import json
import os
import sys
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
LOG_FILE = PROJECT_DIR / "data" / "update_log.json"
sys.path.insert(0, str(Path(__file__).resolve().parent))

START = "2005-01-01"
FRED_SERIES = {"vix": "VIXCLS", "dolar_as": "DTWEXBGS", "yield_as10": "DGS10", "brent": "DCOILBRENTEU"}
ALL_SERIES = ["usdidr", "ihsg", "vix", "dolar_as", "yield_as10", "brent"]
FRANKFURTER_URL = "https://api.frankfurter.dev/v2/rates?base=USD&quotes=IDR&providers=BI&from={start}"


# ======================================================================
# Membaca & menyimpan data mentah (format: date,<nama>)
# ======================================================================
def load_raw(name: str) -> pd.Series:
    f = RAW_DIR / f"{name}.csv"
    if not f.exists():
        return pd.Series(dtype=float, name=name)
    s = pd.read_csv(f, parse_dates=["date"], index_col="date")[name].astype(float).dropna()
    return s[~s.index.duplicated(keep="last")].sort_index()


def save_raw(s: pd.Series) -> None:
    s = s[~s.index.duplicated(keep="last")].sort_index()
    df = s.to_frame()
    df.index.name = "date"
    df.to_csv(RAW_DIR / f"{s.name}.csv")


def merge(old: pd.Series, new: pd.Series, only_after_last: bool) -> tuple[pd.Series, int]:
    """Gabungkan data baru ke data lama. Mengembalikan (seri gabungan, jumlah tanggal baru)."""
    if only_after_last and len(old):
        new = new[new.index > old.index.max()]
    added = int((~new.index.isin(old.index)).sum())
    combined = pd.concat([old, new])                       # nilai baru menimpa tanggal yang sama
    return combined[~combined.index.duplicated(keep="last")].sort_index(), added


# ======================================================================
# Sumber 1: FRED
# ======================================================================
def update_fred() -> list[dict]:
    try:
        from dotenv import load_dotenv
        from fredapi import Fred
    except ImportError as e:
        return [{"seri": n, "ok": False, "pesan": f"paket belum terpasang: {e.name}"} for n in FRED_SERIES]

    load_dotenv(PROJECT_DIR / ".env")
    key = os.getenv("FRED_API_KEY")
    if not key:
        return [{"seri": n, "ok": False, "pesan": "FRED_API_KEY belum diisi di .env"} for n in FRED_SERIES]
    fred, out = Fred(api_key=key), []
    for name, sid in FRED_SERIES.items():
        try:
            s = fred.get_series(sid, observation_start=START).dropna().rename(name)
            s.index = pd.to_datetime(s.index).normalize()
            merged, added = merge(load_raw(name), s, only_after_last=False)
            save_raw(merged)
            out.append({"seri": name, "ok": True, "baru": added, "terakhir": str(merged.index.max().date())})
        except Exception as e:                       # satu seri gagal tidak menghentikan yang lain
            out.append({"seri": name, "ok": False, "pesan": str(e)[:200]})
    return out


# ======================================================================
# Sumber 2: Frankfurter (kurs transaksi Bank Indonesia)
# ======================================================================
def update_usdidr_api() -> dict:
    old = load_raw("usdidr")
    start = (old.index.max() + timedelta(days=1)).date() if len(old) else date(2024, 1, 2)
    if start > date.today():
        return {"seri": "usdidr", "ok": True, "baru": 0, "terakhir": str(old.index.max().date()),
                "pesan": "sudah terbaru"}
    try:
        req = urllib.request.Request(FRANKFURTER_URL.format(start=start), headers={"User-Agent": "ews-sa-ga"})
        with urllib.request.urlopen(req, timeout=30) as r:
            rows = json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        if e.code == 404:                            # belum ada data baru
            return {"seri": "usdidr", "ok": True, "baru": 0, "terakhir": str(old.index.max().date())}
        return {"seri": "usdidr", "ok": False, "pesan": f"HTTP {e.code}"}
    except Exception as e:
        return {"seri": "usdidr", "ok": False, "pesan": str(e)[:200]}

    rows = [r for r in rows if r.get("quote") == "IDR"]
    new = pd.Series({pd.Timestamp(r["date"]): float(r["rate"]) for r in rows}, name="usdidr", dtype=float)
    merged, added = merge(old, new, only_after_last=True)
    save_raw(merged)
    return {"seri": "usdidr", "ok": True, "baru": added, "terakhir": str(merged.index.max().date()),
            "pesan": "Frankfurter / Bank Indonesia"}


# ======================================================================
# Sumber 3: berkas CSV Investing.com (IHSG atau USD/IDR)
# ======================================================================
def parse_investing_csv(content: bytes, name: str) -> pd.Series:
    """Format Investing.com: kolom "Date" (MM/DD/YYYY) dan "Price" (angka dengan koma ribuan)."""
    df = pd.read_csv(io.BytesIO(content), encoding="utf-8-sig", thousands=",")
    if not {"Date", "Price"}.issubset(df.columns):
        raise ValueError("Kolom 'Date' dan 'Price' tidak ditemukan. Pastikan berkas CSV dari Investing.com.")
    s = pd.Series(pd.to_numeric(df["Price"], errors="coerce").to_numpy(),
                  index=pd.to_datetime(df["Date"], format="%m/%d/%Y"), name=name).dropna()
    if s.empty:
        raise ValueError("Berkas tidak berisi data harga.")
    return s.sort_index()


def import_investing(name: str, content: bytes) -> dict:
    new = parse_investing_csv(content, name)
    merged, added = merge(load_raw(name), new, only_after_last=False)
    save_raw(merged)
    return {"seri": name, "ok": True, "baru": added, "terakhir": str(merged.index.max().date()),
            "pesan": f"CSV Investing.com ({new.index.min().date()} s.d. {new.index.max().date()})"}


# ======================================================================
# Bangun ulang dataset & catat log
# ======================================================================
def rebuild_dataset() -> str:
    import prepare_data
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        prepare_data.main()
    return buf.getvalue()


def status() -> dict:
    """Tanggal terakhir setiap seri mentah dan dataset, plus riwayat pembaruan."""
    series = {}
    for name in ALL_SERIES:
        s = load_raw(name)
        series[name] = str(s.index.max().date()) if len(s) else None
    ds = PROJECT_DIR / "data" / "processed" / "dataset.csv"
    last_ds = pd.read_csv(ds, usecols=["date"])["date"].iloc[-1] if ds.exists() else None
    log = json.loads(LOG_FILE.read_text()) if LOG_FILE.exists() else []
    return {"series": series, "dataset": last_ds, "log": log}


def write_log(entry: dict) -> None:
    log = json.loads(LOG_FILE.read_text()) if LOG_FILE.exists() else []
    LOG_FILE.write_text(json.dumps(([entry] + log)[:30], indent=1, ensure_ascii=False))


def run_update(use_api: bool = True, files: dict[str, bytes] | None = None, source: str = "manual") -> dict:
    """Satu kali pembaruan lengkap: ambil data -> bangun ulang dataset -> catat log."""
    before = status()["dataset"]
    results = []
    if use_api:
        results += update_fred()
        results.append(update_usdidr_api())
    for name, content in (files or {}).items():
        try:
            results.append(import_investing(name, content))
        except Exception as e:
            results.append({"seri": name, "ok": False, "pesan": str(e)[:200]})
    try:
        rebuild_dataset()
        rebuilt, err = True, None
    except Exception as e:
        rebuilt, err = False, str(e)[:300]
    after = status()["dataset"]
    entry = {"waktu": datetime.now().strftime("%Y-%m-%d %H:%M"), "sumber": source, "hasil": results,
             "dataset_sebelum": before, "dataset_sesudah": after, "dibangun_ulang": rebuilt, "galat": err}
    write_log(entry)
    return entry


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ihsg", help="berkas CSV IHSG dari Investing.com")
    ap.add_argument("--usdidr", help="berkas CSV USD/IDR dari Investing.com")
    ap.add_argument("--no-api", action="store_true", help="jangan ambil data dari FRED/Frankfurter")
    args = ap.parse_args()
    files = {n: Path(p).expanduser().read_bytes() for n, p in [("ihsg", args.ihsg), ("usdidr", args.usdidr)] if p}

    e = run_update(use_api=not args.no_api, files=files, source="terminal")
    for r in e["hasil"]:
        info = f"{r.get('baru', 0)} tanggal baru, terakhir {r.get('terakhir')}" if r["ok"] else f"GAGAL: {r['pesan']}"
        print(f"  {r['seri']:<11} {info}")
    print(f"Dataset: {e['dataset_sebelum']} -> {e['dataset_sesudah']}"
          + ("" if e["dibangun_ulang"] else f"  (GAGAL dibangun ulang: {e['galat']})"))
    if e["dataset_sesudah"] == e["dataset_sebelum"]:
        print("Catatan: dataset mengikuti kalender IHSG. Bila IHSG belum diperbarui, tidak ada hari baru.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
