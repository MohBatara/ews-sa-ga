"""
update_data.py
Tahap 11: memperbarui data EWS setiap hari.

Sumber data:
  - VIX, indeks dolar AS, yield AS 10 th, Brent : FRED API (kunci FRED_API_KEY di berkas .env)
  - Kurs USD/IDR : Frankfurter API, penyedia Bank Indonesia (gratis, tanpa kunci).
                   Hanya hari SETELAH data terakhir yang ditambahkan; riwayat lama tidak diubah.
  - IHSG         : dicoba berurutan sampai ada yang berhasil:
                     1. EODHD API (resmi; kunci gratis EODHD_API_KEY di .env, 20 panggilan per hari)
                     2. Yahoo Finance chart v8 lewat program curl bawaan macOS
                     3. Yahoo Finance chart v8 lewat urllib Python
                   Yahoo sering menolak klien Python dengan HTTP 429 karena sidik TLS-nya, sedangkan curl
                   bawaan sistem biasanya diterima. Sama seperti kurs, hanya hari SETELAH data terakhir yang
                   ditambahkan, dan data API dicocokkan dulu dengan data lama; bila berbeda, tidak disimpan.
  - Cadangan     : berkas CSV Investing.com (IHSG atau USD/IDR) tetap bisa diunggah bila API sedang gagal.

Setelah data mentah diperbarui, dataset dibangun ulang dengan prepare_data.py.
Model (variabel terpilih & koefisien) TIDAK diestimasi ulang: model tetap memakai data latih 2006-2019,
yang berubah hanya data terbaru dan peluang tekanannya.

Cara menjalankan dari Terminal:
    python src/update_data.py                                   # FRED + USD/IDR + IHSG dari API
    python src/update_data.py --cek-ihsg                        # uji API IHSG saja, tanpa menyimpan
    python src/update_data.py --ihsg ~/Downloads/ihsg.csv       # cadangan: IHSG dari CSV Investing.com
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
import shutil
import subprocess
import time
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo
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
# EODHD: simbol IHSG bawaan JKSE.INDX; bisa diganti lewat EODHD_SIMBOL_IHSG di .env.
# Satu panggilan per pembaruan (kuota gratis 20 per hari).
EODHD_URL = "https://eodhd.com/api/eod/{simbol}?api_token={key}&fmt=json&period=d&from={mulai}"
# Yahoo Finance chart v8: ^JKSE = IHSG. Dua host dicoba bergantian bila salah satu menolak.
YAHOO_HOSTS = ["query1.finance.yahoo.com", "query2.finance.yahoo.com"]
YAHOO_URL = "https://{host}/v8/finance/chart/%5EJKSE?period1={p1}&period2={p2}&interval=1d&events=history"
YAHOO_HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                               "(KHTML, like Gecko) Chrome/124.0 Safari/537.36", "Accept": "application/json"}
IHSG_TUTUP = (16, 30)        # setelah pukul 16.30 WIB harga penutupan hari itu dianggap final
IHSG_BATAS_SELISIH = 0.002   # median selisih relatif maksimum dengan data lama (0,2%)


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
# Sumber 3: Yahoo Finance (IHSG)
# ======================================================================
def parse_yahoo_chart(payload: dict, sekarang_wib: datetime) -> pd.Series:
    """JSON chart v8 -> Series harga penutupan IHSG berindeks tanggal bursa (WIB).
    - timestamp Yahoo dalam detik UTC; ditambah gmtoffset bursa (25200 detik = 7 jam) agar tanggalnya tanggal Jakarta.
    - Harga null (hari libur atau data belum lengkap) dibuang.
    - Bar hari ini dibuang bila belum lewat 16.30 WIB, karena bursa mungkin masih buka dan harganya belum final."""
    chart = payload.get("chart") or {}
    if chart.get("error"):
        raise ValueError(f"Yahoo: {chart['error'].get('description', chart['error'])}")
    hasil = (chart.get("result") or [None])[0]
    if not hasil or not hasil.get("timestamp"):
        raise ValueError("Yahoo tidak mengirim data harga.")
    offset = int(hasil.get("meta", {}).get("gmtoffset", 25200))
    tutup = hasil["indicators"]["quote"][0]["close"]
    tanggal = pd.to_datetime([t + offset for t in hasil["timestamp"]], unit="s").normalize()
    s = pd.Series(pd.to_numeric(tutup, errors="coerce"), index=tanggal, name="ihsg", dtype=float).dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    hari_ini = pd.Timestamp(sekarang_wib.date())
    if (sekarang_wib.hour, sekarang_wib.minute) < IHSG_TUTUP:
        s = s[s.index < hari_ini]
    return s


def _periode_yahoo(mulai: date) -> tuple[int, int, datetime]:
    sekarang_wib = datetime.now(ZoneInfo("Asia/Jakarta")).replace(tzinfo=None)
    p1 = int(pd.Timestamp(mulai).tz_localize("UTC").timestamp())     # detik sejak 1970 (UTC)
    return p1, int(time.time()) + 86_400, sekarang_wib


def ambil_ihsg_yahoo(mulai: date) -> pd.Series:
    """Yahoo lewat urllib Python. Sering ditolak (HTTP 429) karena sidik TLS Python dikenali sebagai skrip."""
    p1, p2, sekarang_wib = _periode_yahoo(mulai)
    galat = None
    for host in YAHOO_HOSTS:
        try:
            req = urllib.request.Request(YAHOO_URL.format(host=host, p1=p1, p2=p2), headers=YAHOO_HEADERS)
            with urllib.request.urlopen(req, timeout=30) as r:
                return parse_yahoo_chart(json.loads(r.read().decode()), sekarang_wib)
        except urllib.error.HTTPError as e:
            galat = f"HTTP {e.code} dari {host}"
        except Exception as e:
            galat = f"{host}: {str(e)[:150]}"
    raise RuntimeError(galat or "gagal menghubungi Yahoo")


def ambil_ihsg_yahoo_curl(mulai: date, jalankan=subprocess.run) -> pd.Series:
    """Yahoo lewat program curl bawaan sistem (macOS/Linux). Permintaannya sama, tetapi jabat tangan TLS-nya
    berasal dari curl sistem, sehingga biasanya tidak ditolak seperti urllib.
    Parameter jalankan bisa diganti saat pengujian."""
    if not shutil.which("curl"):
        raise RuntimeError("program curl tidak ditemukan")
    p1, p2, sekarang_wib = _periode_yahoo(mulai)
    galat = None
    for host in YAHOO_HOSTS:
        url = YAHOO_URL.format(host=host, p1=p1, p2=p2)
        hasil = jalankan(["curl", "-sS", "--compressed", "--max-time", "30", "-A", YAHOO_HEADERS["User-Agent"],
                          "-H", "Accept: application/json", "-w", "\n%{http_code}", url],
                         capture_output=True, text=True, timeout=40)
        if hasil.returncode != 0:
            galat = f"curl {host}: {hasil.stderr.strip()[:150]}"
            continue
        isi, _, kode = hasil.stdout.rpartition("\n")
        if kode.strip() != "200":
            galat = f"HTTP {kode.strip()} dari {host} (curl)"
            continue
        return parse_yahoo_chart(json.loads(isi), sekarang_wib)
    raise RuntimeError(galat or "gagal menghubungi Yahoo lewat curl")


def parse_eodhd(rows: list, sekarang_wib: datetime) -> pd.Series:
    """JSON EODHD [{"date": "2026-12-03", "close": 7150.2, ...}, ...] -> Series harga penutupan IHSG."""
    if isinstance(rows, dict):                       # EODHD mengirim objek berisi pesan bila ada galat
        raise ValueError(f"EODHD: {rows.get('message') or rows.get('error') or rows}")
    s = pd.Series({pd.Timestamp(r["date"]): r.get("close") for r in rows}, name="ihsg", dtype=float).dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    if (sekarang_wib.hour, sekarang_wib.minute) < IHSG_TUTUP:
        s = s[s.index < pd.Timestamp(sekarang_wib.date())]
    if s.empty:
        raise ValueError("EODHD tidak mengirim data harga.")
    return s


def ambil_ihsg_eodhd(mulai: date) -> pd.Series:
    """EODHD API resmi. Butuh kunci gratis di .env: EODHD_API_KEY=..."""
    try:
        from dotenv import load_dotenv
        load_dotenv(PROJECT_DIR / ".env")
    except ImportError:
        pass
    key = os.getenv("EODHD_API_KEY")
    if not key:
        raise RuntimeError("EODHD_API_KEY belum diisi di .env")
    simbol = os.getenv("EODHD_SIMBOL_IHSG", "JKSE.INDX")
    req = urllib.request.Request(EODHD_URL.format(simbol=simbol, key=key, mulai=mulai), headers={"User-Agent": "ews-sa-ga"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            rows = json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        pesan = {401: "kunci ditolak", 402: "kuota harian habis", 403: "tidak termasuk paket gratis",
                 404: f"simbol {simbol} tidak dikenal; isi EODHD_SIMBOL_IHSG di .env", 429: "terlalu sering"}
        raise RuntimeError(f"HTTP {e.code} dari EODHD ({pesan.get(e.code, 'galat')})")
    sekarang_wib = datetime.now(ZoneInfo("Asia/Jakarta")).replace(tzinfo=None)
    return parse_eodhd(rows, sekarang_wib)


# Urutan jalur pengambilan IHSG: yang pertama berhasil dipakai
SUMBER_IHSG = [("EODHD", ambil_ihsg_eodhd), ("Yahoo lewat curl", ambil_ihsg_yahoo_curl),
               ("Yahoo lewat Python", ambil_ihsg_yahoo)]


def ambil_ihsg(mulai: date) -> tuple[pd.Series, str, list[str]]:
    """Coba setiap jalur berurutan. Mengembalikan (data, nama jalur yang berhasil, catatan jalur yang gagal)."""
    catatan = []
    for nama, fungsi in SUMBER_IHSG:
        try:
            return fungsi(mulai), nama, catatan
        except Exception as e:
            catatan.append(f"{nama}: {str(e)[:160]}")
    raise RuntimeError("; ".join(catatan))


def cocokkan(lama: pd.Series, baru: pd.Series) -> dict:
    """Bandingkan data API dengan data lama pada tanggal yang sama (pengaman sebelum menyimpan)."""
    sama = lama.index.intersection(baru.index)
    if len(sama) == 0:
        return {"hari": 0, "median": None, "maks": None}
    rel = (baru[sama] / lama[sama] - 1).abs()
    return {"hari": int(len(sama)), "median": float(rel.median()), "maks": float(rel.max())}


def update_ihsg_api() -> dict:
    old = load_raw("ihsg")
    # Ambil 45 hari sebelum data terakhir juga, untuk dicocokkan dengan data lama
    mulai = (old.index.max() - timedelta(days=45)).date() if len(old) else date(2024, 1, 2)
    try:
        new, sumber, _ = ambil_ihsg(mulai)
    except Exception as e:
        return {"seri": "ihsg", "ok": False, "pesan": f"API IHSG gagal ({str(e)[:400]}). Unggah CSV sebagai cadangan."}

    cek = cocokkan(old, new)
    if cek["hari"] >= 3 and cek["median"] > IHSG_BATAS_SELISIH:
        return {"seri": "ihsg", "ok": False,
                "pesan": f"Data {sumber} berbeda dari data lama (median selisih {cek['median']:.2%} pada "
                         f"{cek['hari']} hari yang sama). Tidak disimpan; periksa atau unggah CSV."}
    merged, added = merge(old, new, only_after_last=True)
    save_raw(merged)
    info = (f"cocok dengan data lama pada {cek['hari']} hari, selisih maks {cek['maks']:.3%}"
            if cek["hari"] else "tidak ada tanggal yang sama untuk dicocokkan")
    return {"seri": "ihsg", "ok": True, "baru": added, "terakhir": str(merged.index.max().date()),
            "pesan": f"{sumber}; {info}"}


def cek_ihsg() -> int:
    """Uji API IHSG dari Terminal tanpa menyimpan apa pun."""
    old = load_raw("ihsg")
    mulai = (old.index.max() - timedelta(days=45)).date() if len(old) else date.today() - timedelta(days=60)
    new = None
    for nama, fungsi in SUMBER_IHSG:
        try:
            hasil = fungsi(mulai)
            print(f"  {nama:<20} BERHASIL, {len(hasil)} hari bursa")
            if new is None:
                new, sumber = hasil, nama
        except Exception as e:
            print(f"  {nama:<20} gagal: {str(e)[:160]}")
    if new is None:
        print("Semua jalur gagal. Sementara gunakan unggah CSV Investing.com.")
        return 1
    print(f"Dipakai: {sumber}, {new.index.min().date()} sampai {new.index.max().date()}.")
    print("Lima hari terakhir dari API:")
    for t, v in new.tail(5).items():
        lama = f"   data lama {old[t]:,.2f}" if t in old.index else "   (baru)"
        print(f"  {t.date()}  {v:,.2f}{lama}")
    cek = cocokkan(old, new)
    if cek["hari"]:
        print(f"Dicocokkan dengan data lama pada {cek['hari']} hari: median selisih {cek['median']:.4%}, "
              f"maksimum {cek['maks']:.4%} (batas aman {IHSG_BATAS_SELISIH:.1%}).")
    baru = new[new.index > old.index.max()] if len(old) else new
    print(f"Hari baru yang akan ditambahkan bila diperbarui: {len(baru)}.")
    return 0


# ======================================================================
# Sumber 4: berkas CSV Investing.com (IHSG atau USD/IDR)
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
        results.append(update_ihsg_api())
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
    ap.add_argument("--no-api", action="store_true", help="jangan ambil data dari FRED/Frankfurter/Yahoo")
    ap.add_argument("--cek-ihsg", action="store_true", help="uji API IHSG saja, tanpa menyimpan")
    ap.add_argument("--tanpa-berita", action="store_true", help="jangan perbarui arsip berita GDELT sesudahnya")
    args = ap.parse_args()
    if args.cek_ihsg:
        return cek_ihsg()
    files = {n: Path(p).expanduser().read_bytes() for n, p in [("ihsg", args.ihsg), ("usdidr", args.usdidr)] if p}

    e = run_update(use_api=not args.no_api, files=files, source="terminal")
    for r in e["hasil"]:
        info = f"{r.get('baru', 0)} tanggal baru, terakhir {r.get('terakhir')}" if r["ok"] else f"GAGAL: {r['pesan']}"
        print(f"  {r['seri']:<11} {info}")
    print(f"Dataset: {e['dataset_sebelum']} -> {e['dataset_sesudah']}"
          + ("" if e["dibangun_ulang"] else f"  (GAGAL dibangun ulang: {e['galat']})"))
    if e["dataset_sesudah"] == e["dataset_sebelum"]:
        print("Catatan: dataset mengikuti kalender IHSG. Bila IHSG belum diperbarui, tidak ada hari baru.")
    if not args.tanpa_berita:
        import berita                                  # src/berita.py: arsip berita periode merah (GDELT)
        berita.perbarui_aman()
    return 0


if __name__ == "__main__":
    sys.exit(main())
