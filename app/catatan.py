"""
app/catatan.py
Catatan dunia nyata untuk periode merah (status Waspada), mirip "Service" di Laravel.

Model EWS hanya membaca angka pasar. Modul ini menyandingkan setiap periode merah dengan:
  1. ringkasan angka pasar selama periode itu (IHSG, rupiah, VIX), dihitung dari data mentah;
  2. catatan peristiwa yang dikurasi sendiri di data/peristiwa.csv (untuk periode lama);
  3. arsip berita otomatis dari GDELT di data/berita.json (diisi oleh src/berita.py --perbarui).

Berita dan peristiwa ditampilkan sebagai konteks, bukan sebagai bukti sebab-akibat.
"""

import csv
import json
from datetime import date, timedelta
from functools import lru_cache

import pandas as pd

from app.core import RAW_DIR
from app.ews_service import get_ews

DATA_DIR = RAW_DIR.parent
PERISTIWA_FILE = DATA_DIR / "peristiwa.csv"
BERITA_FILE = DATA_DIR / "berita.json"

CELAH = 3                 # hari merah yang berjarak paling lama 3 hari bursa digabung jadi satu periode
SEBELUM_HARI = 20         # peristiwa sampai 20 hari kalender sebelum periode dimulai masih dihitung
SESUDAH_HARI = 5          # dan sampai 5 hari kalender sesudah periode berakhir

# Indikator yang diringkas per periode: (berkas, nama, arah risiko). Arah +1 = naik berarti lebih tertekan.
PASAR_RINGKAS = [("ihsg", "IHSG", -1), ("usdidr", "Kurs USD/IDR", +1), ("vix", "VIX", +1)]


# Nama media yang mudah dibaca, dicocokkan dengan akhir nama domain dari GDELT
NAMA_MEDIA = {
    "kontan.co.id": "Kontan", "cnbcindonesia.com": "CNBC Indonesia", "bisnis.com": "Bisnis.com",
    "antaranews.com": "Antara", "katadata.co.id": "Katadata", "kompas.com": "Kompas", "kompas.id": "Kompas",
    "tempo.co": "Tempo", "detik.com": "detikcom", "cnnindonesia.com": "CNN Indonesia", "idxchannel.com": "IDX Channel",
    "investor.id": "Investor Daily", "liputan6.com": "Liputan6", "republika.co.id": "Republika",
    "thejakartapost.com": "The Jakarta Post", "jakartaglobe.id": "Jakarta Globe", "okezone.com": "Okezone",
    "sindonews.com": "SINDOnews", "merdeka.com": "Merdeka", "rri.co.id": "RRI", "metrotvnews.com": "Metro TV",
    "reuters.com": "Reuters", "bloomberg.com": "Bloomberg",
}


def nama_media(domain: str) -> str:
    d = (domain or "").lower()
    for akhir, nama in NAMA_MEDIA.items():
        if d == akhir or d.endswith("." + akhir):
            return nama
    return d


def periode_merah(dates: list[str], p: list[float], ambang: float, celah: int = CELAH) -> list[dict]:
    """Kelompokkan hari berstatus Waspada (p >= ambang) menjadi periode. Hasil: terlama di depan.
    Aturannya sama dengan pita merah di grafik Beranda, jadi periode di sini cocok dengan yang dilihat pembaca."""
    kelompok, a, b = [], None, None
    for i, v in enumerate(p):
        if v < ambang:
            continue
        if a is not None and i - b <= celah + 1:
            b = i
        else:
            if a is not None:
                kelompok.append((a, b))
            a = b = i
    if a is not None:
        kelompok.append((a, b))
    return [{"mulai": dates[x], "akhir": dates[y], "i_mulai": x, "i_akhir": y,
             "hari": sum(1 for v in p[x:y + 1] if v >= ambang), "puncak": max(p[x:y + 1])}
            for x, y in kelompok]


def baca_peristiwa() -> list[dict]:
    """Catatan peristiwa dari data/peristiwa.csv (kolom: tanggal, judul, keterangan, sumber_media, sumber_url)."""
    if not PERISTIWA_FILE.exists():
        return []
    with PERISTIWA_FILE.open(encoding="utf-8") as f:
        baris = [r for r in csv.DictReader(f) if (r.get("tanggal") or "").strip()]
    hasil = []
    for r in baris:
        try:
            date.fromisoformat(r["tanggal"].strip())
        except ValueError:
            continue                                   # baris dengan tanggal salah tulis dilewati, tidak membuat galat
        hasil.append({k: (v or "").strip() for k, v in r.items() if k})
    return sorted(hasil, key=lambda r: r["tanggal"])


def baca_berita() -> dict:
    """Arsip berita GDELT: {tanggal_mulai_periode: {mulai, akhir, diambil, artikel: [...]}}."""
    if not BERITA_FILE.exists():
        return {}
    try:
        return json.loads(BERITA_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


@lru_cache
def seri_mentah(key: str) -> pd.Series:
    f = RAW_DIR / f"{key}.csv"
    if not f.exists():
        return pd.Series(dtype=float)
    return pd.read_csv(f, parse_dates=["date"], index_col="date")[key].dropna().sort_index()


def perubahan_pasar(mulai: str, akhir: str) -> list[dict]:
    """Perubahan tiap indikator dari penutupan terakhir SEBELUM periode dimulai sampai akhir periode."""
    hasil = []
    for key, nama, arah in PASAR_RINGKAS:
        s = seri_mentah(key)
        awal, ujung = s[s.index < mulai], s[s.index <= akhir]
        if awal.empty or ujung.empty:
            continue
        v0, v1 = float(awal.iloc[-1]), float(ujung.iloc[-1])
        ubah = v1 / v0 - 1 if v0 else 0.0
        hasil.append({"key": key, "nama": nama, "awal": v0, "akhir": v1, "ubah": ubah,
                      "buruk": ubah * arah > 0})
    return hasil


def _jarak(tgl: str, r: dict) -> int | None:
    """Jarak (hari kalender) peristiwa ke periode: 0 bila di dalam periode, None bila di luar jendela."""
    t, a, b = date.fromisoformat(tgl), date.fromisoformat(r["mulai"]), date.fromisoformat(r["akhir"])
    if a - timedelta(days=SEBELUM_HARI) <= t <= b + timedelta(days=SESUDAH_HARI):
        return 0 if a <= t <= b else min(abs((t - a).days), abs((t - b).days))
    return None


def _berita_periode(arsip: dict, r: dict) -> dict | None:
    """Ambil arsip berita yang tanggalnya tumpang tindih dengan periode (kunci arsip = tanggal mulai saat diambil;
    periode bisa memanjang atau bergabung setelah data baru masuk, jadi dicocokkan dengan tumpang tindih)."""
    cocok = [v for v in arsip.values()
             if v.get("mulai", "9999") <= r["akhir"] and v.get("akhir", "0000") >= r["mulai"]]
    if not cocok:
        return None
    artikel, dilihat = [], set()
    for v in sorted(cocok, key=lambda v: v.get("diambil", ""), reverse=True):
        for a in v.get("artikel", []):
            if a.get("url") and a["url"] not in dilihat:
                dilihat.add(a["url"])
                artikel.append(a)
    artikel.sort(key=lambda a: a.get("tanggal", ""), reverse=True)
    for a in artikel:
        a["media"] = nama_media(a.get("domain", ""))
        t = a.get("tanggal", "")
        a["iso"] = f"{t[:4]}-{t[4:6]}-{t[6:8]}" if len(t) == 8 else t
    return {"diambil": max(v.get("diambil", "") for v in cocok), "artikel": artikel}


def get_catatan_merah() -> dict:
    """Semua data untuk bagian "Apa yang terjadi saat status merah?" di Beranda."""
    e = get_ews()
    s = e["series"]
    semua = periode_merah(s["dates"], s["p"], e["cutoff"])
    peristiwa = baca_peristiwa()
    arsip = baca_berita()
    n = len(s["dates"])

    # Pasangkan tiap peristiwa dengan periode terdekat di dalam jendelanya
    for r in semua:
        r["peristiwa"] = []
    for ev in peristiwa:
        kandidat = [(d, r) for r in semua if (d := _jarak(ev["tanggal"], r)) is not None]
        if kandidat:
            r = min(kandidat, key=lambda x: x[0])[1]
            r["peristiwa"].append(ev)
            ev["periode"] = r["mulai"]

    for r in semua:
        r["tahun"] = r["mulai"][:4]                            # untuk mengelompokkan linimasa per tahun
        r["berlangsung"] = r["i_akhir"] == n - 1           # hari bursa terakhir masih berstatus Waspada
        r["hari_normal"] = n - 1 - r["i_akhir"]               # hari bursa sejak status kembali Normal
        r["bisa_berlanjut"] = 0 < r["hari_normal"] <= CELAH    # jeda pendek: bila merah lagi, masih periode yang sama
        r["pasar"] = perubahan_pasar(r["mulai"], r["akhir"])
        r["berita"] = _berita_periode(arsip, r)

    terakhir = semua[-1] if semua else None
    return {
        "terakhir": terakhir,
        "periode": [r for r in reversed(semua) if r["peristiwa"]],   # linimasa: hanya periode yang punya catatan
        "semua": list(reversed(semua)),                               # semua periode, terbaru di depan
        "terpanjang": max(semua, key=lambda r: r["hari"]) if semua else None,
        "jumlah_periode": len(semua),
        "jumlah_tercatat": sum(1 for r in semua if r["peristiwa"]),
        "penanda": [{"tanggal": ev["tanggal"], "judul": ev["judul"], "media": ev["sumber_media"],
                     "periode": ev.get("periode")} for ev in peristiwa],
        "tanggal_data": s["dates"][-1],
    }
