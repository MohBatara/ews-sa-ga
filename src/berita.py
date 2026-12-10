"""
Arsip berita untuk periode merah (status Waspada) dari GDELT DOC 2.0 API.

Ada dua mode:
  --perbarui  ambil berita untuk periode merah yang belum punya arsip atau masih berlangsung,
              lalu simpan ke data/berita.json. Beranda membaca berkas ini.
              Mode ini juga dijalankan otomatis setelah pembaruan data (update_data.py dan tombol/jadwal di situs).
  --cek       uji coba: tampilkan hasil GDELT di Terminal tanpa menyimpan apa pun.

Cara pakai (dari folder proyek):
    python src/berita.py --perbarui
    python src/berita.py --perbarui --paksa                               (ambil ulang walau sudah ada arsip)
    python src/berita.py --cek
    python src/berita.py --cek --mulai 2026-11-01 --sampai 2026-11-20     (rentang sendiri)
    python src/berita.py --cek --semua                                    (ketiga variasi kueri)

Catatan GDELT:
  - Gratis, tanpa kunci API. Hanya mencari berita sekitar 3 bulan terakhir.
  - Satu permintaan paling banyak 250 artikel. Diminta jeda sekitar 5 detik antarpermintaan.
  - Yang diambil hanya judul, tautan, nama media, dan tanggal (bukan isi artikel).

Periode merah dihitung dengan aturan yang sama dengan grafik di Beranda:
peluang tekanan >= ambang alarm, dan hari merah yang berjarak paling lama 3 hari bursa digabung jadi satu periode.
"""
from __future__ import annotations

import argparse
import json
import sys
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))          # supaya bisa memakai app.ews_service (perhitungan EWS yang sama dengan situs)

GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
JEDA_DETIK = 10                                # GDELT meminta paling sering 1 permintaan per 5 detik; diberi lebih
COBA_ULANG = [15, 30, 60]                      # tunggu (detik) sebelum mencoba lagi setelah ditolak 429
BATAS_HARI_GDELT = 90                          # artikel GDELT hanya tersedia sekitar 3 bulan terakhir
BERKAS_ARSIP = PROJECT_DIR / "data" / "berita.json"
MAKS_ARTIKEL = 10                              # artikel yang disimpan per periode
KUNCI = threading.Lock()                       # mencegah dua pembaruan berita berjalan bersamaan

# Beberapa variasi kueri diuji sekaligus, supaya kelihatan mana yang paling banyak memberi berita relevan.
# GDELT juga mencari di terjemahan bahasa Inggris, jadi kata kunci Inggris ikut dicoba.
KUERI = {
    "Indonesia, kata kunci Indonesia":
        '(rupiah OR IHSG OR "Bank Indonesia" OR "bursa efek" OR "harga saham") sourcecountry:indonesia',
    "Bahasa Indonesia saja":
        '(rupiah OR IHSG OR "Bank Indonesia") sourcelang:indonesian',
    "Indonesia, kata kunci Inggris":
        '(rupiah OR "Jakarta Composite" OR "Indonesian stocks" OR "Bank Indonesia") sourcecountry:indonesia',
}

# Media yang dianggap tepercaya untuk ditampilkan nanti (dicocokkan dengan akhir nama domain)
MEDIA_TEPERCAYA = ["kontan.co.id", "cnbcindonesia.com", "bisnis.com", "antaranews.com", "katadata.co.id",
                   "kompas.com", "kompas.id", "tempo.co", "detik.com", "cnnindonesia.com", "idxchannel.com",
                   "investor.id", "liputan6.com", "republika.co.id", "thejakartapost.com", "jakartaglobe.id",
                   "okezone.com", "sindonews.com", "merdeka.com", "rri.co.id", "metrotvnews.com",
                   "reuters.com", "bloomberg.com"]
KATA_JUDUL = ["rupiah", "ihsg", "saham", "bursa", "bank indonesia", "bi rate", "dolar", "asing", "investor",
              "pasar", "jci", "stock", "market", "currency", "outflow"]


def periode_merah(celah: int = 3) -> list[dict]:
    """Daftar periode merah dari deret EWS: [{mulai, akhir, hari, puncak, berlangsung}], terbaru di akhir.
    Memakai fungsi yang sama dengan Beranda (app/catatan.py), jadi periodenya pasti cocok."""
    from app.catatan import periode_merah as hitung
    from app.ews_service import get_ews
    e = get_ews()
    s = e["series"]
    hasil = hitung(s["dates"], s["p"], e["cutoff"], celah)
    for r in hasil:
        r["berlangsung"] = len(s["dates"]) - 1 - r["i_akhir"] <= celah
    return hasil


def tanya_gdelt(kueri: str, mulai: date, sampai: date, jumlah: int = 75) -> list[dict]:
    """Satu permintaan ke GDELT (mode daftar artikel). Mengembalikan daftar {judul, url, domain, tanggal, bahasa}."""
    param = {
        "query": kueri, "mode": "artlist", "format": "json", "maxrecords": str(jumlah), "sort": "hybridrel",
        "startdatetime": mulai.strftime("%Y%m%d") + "000000", "enddatetime": sampai.strftime("%Y%m%d") + "235959",
    }
    url = GDELT_URL + "?" + urllib.parse.urlencode(param)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (EWS-tugas-akhir; uji berita)"})
    for i, tunggu in enumerate([0] + COBA_ULANG):
        if tunggu:
            print(f"  Ditolak 429, menunggu {tunggu} detik lalu mencoba lagi ({i}/{len(COBA_ULANG)}) ...", flush=True)
            time.sleep(tunggu)
        try:
            with urllib.request.urlopen(req, timeout=40) as r:
                teks = r.read().decode("utf-8", errors="replace")
            break
        except urllib.error.HTTPError as e:
            pesan = e.read().decode("utf-8", errors="replace").strip()[:200]
            if e.code != 429 or i == len(COBA_ULANG):
                raise RuntimeError(f"HTTP {e.code} dari GDELT. Pesannya: {pesan or '(kosong)'}") from None
    try:
        data = json.loads(teks)
    except json.JSONDecodeError:
        # GDELT menjawab dengan teks biasa bila kueri ditolak atau terlalu sering diminta
        raise RuntimeError("GDELT tidak menjawab JSON: " + teks.strip()[:200])
    return [{"judul": a.get("title", "").strip(), "url": a.get("url", ""), "domain": a.get("domain", ""),
             "tanggal": a.get("seendate", "")[:8], "bahasa": a.get("language", "")}
            for a in data.get("articles", [])]


def lolos_saringan(a: dict) -> bool:
    """Media tepercaya dan judulnya memuat kata kunci pasar."""
    dom = a["domain"].lower()
    judul = a["judul"].lower()
    return any(dom == m or dom.endswith("." + m) for m in MEDIA_TEPERCAYA) and any(k in judul for k in KATA_JUDUL)


def _kunci_judul(judul: str) -> str:
    """Judul yang sama dari media sindikasi dianggap satu berita: huruf kecil, hanya huruf dan angka."""
    return re.sub(r"[^a-z0-9]+", "", judul.lower())[:80]


def pilih_artikel(daftar: list[dict], maks: int = MAKS_ARTIKEL) -> list[dict]:
    """Saring, buang duplikat, lalu ambil bergiliran per tanggal (terbaru dulu) supaya tidak menumpuk di satu hari.
    Dalam satu tanggal, berita berbahasa Indonesia didahulukan."""
    unik, dilihat = [], set()
    for a in daftar:
        k = _kunci_judul(a["judul"])
        if a["judul"] and a["url"] and k not in dilihat and lolos_saringan(a):
            dilihat.add(k)
            unik.append(a)
    per_tanggal: dict[str, list[dict]] = {}
    for a in unik:
        per_tanggal.setdefault(a["tanggal"], []).append(a)
    antrean = [sorted(v, key=lambda a: a["bahasa"] != "Indonesian") for _, v in sorted(per_tanggal.items(), reverse=True)]
    hasil = []
    while antrean and len(hasil) < maks:
        for kel in antrean:
            if kel and len(hasil) < maks:
                hasil.append(kel.pop(0))
        antrean = [k for k in antrean if k]
    return sorted(hasil, key=lambda a: a["tanggal"], reverse=True)


def muat_arsip() -> dict:
    if not BERKAS_ARSIP.exists():
        return {}
    try:
        return json.loads(BERKAS_ARSIP.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def simpan_arsip(arsip: dict) -> None:
    """Tulis ke berkas sementara dulu lalu ganti, supaya berkas tidak rusak bila proses terhenti di tengah."""
    BERKAS_ARSIP.parent.mkdir(parents=True, exist_ok=True)
    tmp = BERKAS_ARSIP.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(sorted(arsip.items())), ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(BERKAS_ARSIP)


def _alasan_ambil(r: dict, lama: dict | None, hari_ini: date, paksa: bool) -> str | None:
    """Mengapa periode ini perlu diambil beritanya, atau None bila tidak perlu."""
    if (hari_ini - date.fromisoformat(r["akhir"])).days > BATAS_HARI_GDELT:
        return None                                    # di luar jangkauan GDELT; diisi lewat data/peristiwa.csv
    if lama is None:
        return "belum ada arsip"
    if paksa:
        return "diminta ambil ulang"
    sudah_hari_ini = lama.get("diambil", "")[:10] == hari_ini.isoformat()
    if (lama.get("akhir") != r["akhir"] or r["berlangsung"]) and not sudah_hari_ini:
        return "periode masih berjalan" if r["berlangsung"] else "periode memanjang"
    return None


def perbarui(paksa: bool = False, cetak=print) -> dict:
    """Isi atau segarkan arsip berita untuk periode merah dalam jangkauan GDELT (sekitar 90 hari terakhir).
    Periode yang masih berlangsung disegarkan paling sering sekali sehari."""
    if not KUNCI.acquire(blocking=False):
        cetak("Pembaruan berita lain sedang berjalan, yang ini dilewati.")
        return {"diambil": 0, "gagal": [], "pesan": "sedang berjalan"}
    try:
        hari_ini = date.today()
        semua = periode_merah()
        arsip = muat_arsip()

        # Periode bisa bergabung setelah data baru masuk (jeda merahnya jadi pendek).
        # Arsip lama yang kini berada di dalam periode lain dipindahkan ke kunci periode tersebut.
        for r in semua:
            for k in [k for k in arsip if k != r["mulai"] and r["mulai"] <= k <= r["akhir"]]:
                lama = arsip.pop(k)
                tujuan = arsip.setdefault(r["mulai"], {**lama, "artikel": []})
                tujuan["artikel"] = pilih_artikel(tujuan["artikel"] + lama.get("artikel", []))

        antre = [(r, a) for r in semua if (a := _alasan_ambil(r, arsip.get(r["mulai"]), hari_ini, paksa))]
        if not antre:
            cetak("Berita: tidak ada periode merah yang perlu diambil (semua sudah punya arsip, "
                  f"atau lebih lama dari {BATAS_HARI_GDELT} hari).")
            return {"diambil": 0, "gagal": []}

        diambil, gagal = 0, []
        for i, (r, alasan) in enumerate(antre):
            if i:
                time.sleep(JEDA_DETIK)
            mulai = max(date.fromisoformat(r["mulai"]) - timedelta(days=3), hari_ini - timedelta(days=BATAS_HARI_GDELT - 1))
            sampai = min(date.fromisoformat(r["akhir"]) + timedelta(days=2), hari_ini)
            cetak(f"Berita {r['mulai']} s.d. {r['akhir']} ({alasan}): mencari {mulai} s.d. {sampai} ...")
            try:
                hasil = tanya_gdelt(list(KUERI.values())[0], mulai, sampai, jumlah=150)
                if len([a for a in hasil if lolos_saringan(a)]) < 3:
                    time.sleep(JEDA_DETIK)                 # terlalu sedikit: coba kueri kata kunci Inggris
                    hasil += tanya_gdelt(list(KUERI.values())[2], mulai, sampai, jumlah=100)
            except (urllib.error.URLError, TimeoutError, RuntimeError, OSError) as e:
                cetak(f"  Gagal: {e}")
                gagal.append({"periode": r["mulai"], "pesan": str(e)[:200]})
                continue
            lama = arsip.get(r["mulai"], {}).get("artikel", [])
            artikel = pilih_artikel(lama + hasil)
            arsip[r["mulai"]] = {"mulai": r["mulai"], "akhir": r["akhir"],
                                 "diambil": datetime.now().strftime("%Y-%m-%d %H:%M"), "artikel": artikel}
            simpan_arsip(arsip)                        # simpan tiap periode, supaya hasil tidak hilang bila berikutnya gagal
            diambil += 1
            cetak(f"  {len(hasil)} artikel dari GDELT, {len(artikel)} disimpan.")
        return {"diambil": diambil, "gagal": gagal}
    finally:
        KUNCI.release()


def perbarui_aman(cetak=print) -> None:
    """Dipanggil setelah pembaruan data. Galat apa pun hanya dicetak, tidak menggagalkan pembaruan data."""
    try:
        perbarui(cetak=cetak)
    except Exception as e:                             # noqa: BLE001  berita hanya pelengkap
        cetak(f"Berita tidak diperbarui: {e}")


def cek(mulai: date | None, sampai: date | None, semua_kueri: bool = False) -> None:
    hari_ini = date.today()
    if mulai is None:
        semua = periode_merah()
        if not semua:
            print("Tidak ada periode merah di data EWS.")
            return
        print("Periode merah terakhir di data EWS:")
        for r in semua[-5:]:
            print(f"  {r['mulai']} s.d. {r['akhir']}  ({r['hari']} hari merah, puncak {r['puncak'] * 100:.0f}%)")
        terakhir = semua[-1]
        mulai = date.fromisoformat(terakhir["mulai"]) - timedelta(days=3)
        sampai = date.fromisoformat(terakhir["akhir"])
        print(f"\nYang diuji: periode terakhir, ditambah 3 hari sebelumnya: {mulai} s.d. {sampai}")
    else:
        sampai = sampai or hari_ini
        print(f"Yang diuji: rentang pilihan {mulai} s.d. {sampai}")

    if (hari_ini - mulai).days > BATAS_HARI_GDELT:
        print(f"\nPERHATIAN: awal rentang lebih dari {BATAS_HARI_GDELT} hari lalu. GDELT hanya menjamin berita "
              "sekitar 3 bulan terakhir, jadi hasilnya bisa kosong. Periode lama perlu catatan manual.")

    daftar = list(KUERI.items()) if semua_kueri else list(KUERI.items())[:1]
    for i, (nama, q) in enumerate(daftar):
        if i:
            time.sleep(JEDA_DETIK)
        print(f"\n=== Kueri: {nama} ===")
        try:
            hasil = tanya_gdelt(q, mulai, sampai)
        except (urllib.error.URLError, TimeoutError, RuntimeError) as e:
            print(f"  Gagal: {e}")
            continue
        lolos = [a for a in hasil if lolos_saringan(a)]
        print(f"  {len(hasil)} artikel ditemukan, {len(lolos)} lolos saringan (media tepercaya + kata kunci di judul)")
        for a in (lolos or hasil)[:10]:
            t = a["tanggal"]
            print(f"  - {t[:4]}-{t[4:6]}-{t[6:8]}  {a['domain']:<22} {a['judul'][:95]}")
        if hasil and not lolos:
            print("  (yang tampil di atas belum disaring, karena tidak ada yang lolos saringan)")
        media = sorted({a["domain"] for a in hasil})
        if media:
            print(f"  Media yang muncul: {', '.join(media[:15])}{' ...' if len(media) > 15 else ''}")

    print("\nSelesai. Belum ada yang disimpan; skrip ini hanya untuk melihat apakah hasil GDELT layak dipakai.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Arsip berita GDELT untuk periode merah EWS")
    ap.add_argument("--perbarui", action="store_true", help="ambil berita periode merah dan simpan ke data/berita.json")
    ap.add_argument("--paksa", action="store_true", help="dengan --perbarui: ambil ulang walau arsip sudah ada")
    ap.add_argument("--cek", action="store_true", help="ambil dan tampilkan berita untuk periode merah terakhir")
    ap.add_argument("--mulai", type=date.fromisoformat, help="awal rentang sendiri, format YYYY-MM-DD")
    ap.add_argument("--sampai", type=date.fromisoformat, help="akhir rentang sendiri, format YYYY-MM-DD")
    ap.add_argument("--semua", action="store_true", help="coba ketiga variasi kueri (bawaan: hanya kueri pertama)")
    a = ap.parse_args()
    if a.perbarui:
        h = perbarui(paksa=a.paksa)
        print(f"Selesai: {h['diambil']} periode diperbarui, {len(h['gagal'])} gagal. Berkas: {BERKAS_ARSIP}")
        return
    if not a.cek:
        ap.print_help()
        return
    cek(a.mulai, a.sampai, a.semua)


if __name__ == "__main__":
    main()
