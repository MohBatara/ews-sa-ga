"""
fetch_data.py
Tahap 1: menarik data harian dari Yahoo Finance dan FRED, lalu menyimpannya
sebagai CSV mentah di folder data/raw/ (sekaligus menjadi cadangan saat demo).

Cara menjalankan (dari folder proyek, dengan virtual environment aktif):
    python src/fetch_data.py
"""

import os
import sys
from pathlib import Path

import pandas as pd
import yfinance as yf
from dotenv import load_dotenv
from fredapi import Fred

# Tanggal awal data (sesuai rancangan: 2005 sampai data terbaru)
START = "2005-01-01"

# Folder penyimpanan: <folder proyek>/data/raw/
PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"

# Seri dari Yahoo Finance: nama file -> kode ticker
YAHOO_SERIES = {
    # "usdidr": "IDR=X",   # kurs Rupiah per USD
    # "ihsg": "^JKSE",     # Indeks Harga Saham Gabungan
}

# Seri dari FRED: nama file -> kode seri FRED
FRED_SERIES = {
    "vix": "VIXCLS",            # indeks volatilitas pasar saham AS
    "dolar_as": "DTWEXBGS",     # indeks nilai tukar dolar AS (broad); data mulai 2006
    "yield_as10": "DGS10",      # yield obligasi pemerintah AS tenor 10 tahun
    "brent": "DCOILBRENTEU",    # harga minyak mentah Brent
}


def fetch_yahoo(name: str, ticker: str) -> pd.Series:
    """Ambil harga penutupan harian satu ticker dari Yahoo Finance."""
    hist = yf.Ticker(ticker).history(start=START, auto_adjust=False)
    if hist.empty:
        raise RuntimeError(f"Yahoo Finance tidak mengembalikan data untuk {ticker}")
    s = hist["Close"].copy()
    # Yahoo memberi tanggal dengan zona waktu; ubah menjadi tanggal biasa (tanpa jam)
    idx = pd.to_datetime(s.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    s.index = idx.normalize()
    return s.rename(name)


def fetch_fred(fred: Fred, name: str, series_id: str) -> pd.Series:
    """Ambil satu seri harian dari FRED melalui API resminya."""
    s = fred.get_series(series_id, observation_start=START)
    if s is None or s.empty:
        raise RuntimeError(f"FRED tidak mengembalikan data untuk {series_id}")
    s.index = pd.to_datetime(s.index).normalize()
    return s.rename(name)


def save_and_report(s: pd.Series) -> None:
    """Simpan seri ke CSV dan cetak ringkasan untuk pengecekan."""
    s = s.sort_index()
    s = s[~s.index.duplicated(keep="last")]   # buang tanggal ganda bila ada
    df = s.to_frame()
    df.index.name = "date"
    path = RAW_DIR / f"{s.name}.csv"
    df.to_csv(path)
    print(f"  {s.name:<11} {len(s):>6} baris | {s.index.min().date()} s.d. {s.index.max().date()} "
          f"| kosong: {int(s.isna().sum())} | -> {path.relative_to(PROJECT_DIR)}")


def main() -> int:
    load_dotenv(PROJECT_DIR / ".env")           # membaca FRED_API_KEY dari file .env
    api_key = os.getenv("FRED_API_KEY")
    if not api_key:
        print("FRED_API_KEY belum diisi di file .env. Lihat langkah 3 di panduan.")
        return 1

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    failed = []

    print("Yahoo Finance:")
    for name, ticker in YAHOO_SERIES.items():
        try:
            save_and_report(fetch_yahoo(name, ticker))
        except Exception as e:                  # satu seri gagal tidak menghentikan seri lain
            failed.append(name)
            print(f"  {name:<11} GAGAL: {e}")

    print("FRED:")
    fred = Fred(api_key=api_key)
    for name, series_id in FRED_SERIES.items():
        try:
            save_and_report(fetch_fred(fred, name, series_id))
        except Exception as e:
            failed.append(name)
            print(f"  {name:<11} GAGAL: {e}")

    if failed:
        print(f"\nSelesai dengan {len(failed)} seri gagal: {', '.join(failed)}")
        return 1
    print("\nSemua seri berhasil ditarik.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
