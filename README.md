# Seleksi Variabel Regresi Logistik dengan Simulated Annealing dan Genetic Algorithm

**Studi kasus: early warning system (EWS) tekanan pasar keuangan Indonesia dengan data harian**

Final project mata kuliah Komputasi Statistik Intensif (Topik B). Aplikasi web interaktif untuk menjalankan,
memvisualisasikan, dan membandingkan Simulated Annealing (SA) dan Genetic Algorithm (GA) pada masalah
seleksi variabel *best subset* regresi logistik dengan kriteria BIC, mengikuti kerangka Hu & Cai (2017).

## Masalah

- 32 kandidat variabel (16 indikator × lag 0 dan 5 hari bursa), sehingga ada 2³² ≈ 4,3 miliar kemungkinan model.
- Fungsi tujuan: `BIC(s) = −2 ln L(s) + (|s| + 1) ln n`, dengan `s` vektor biner variabel terpilih.
- Target: terjadi tekanan pasar (indeks tekanan pasar > persentil 95 data latih) dalam 10 hari bursa ke depan.
- Data latih 2006–2019, data uji 2020–sekarang.

## Struktur proyek

```
ews-sa-ga/
├── src/
│   ├── fetch_data.py       ambil data FRED (VIX, indeks dolar AS, yield AS 10 th, Brent)
│   ├── prepare_data.py     fitur, indeks tekanan pasar, target -> data/processed/dataset.csv
│   ├── model.py            regresi logistik (Newton-Raphson), fungsi tujuan BIC, evaluasi
│   ├── sa.py               Simulated Annealing
│   ├── ga.py               Genetic Algorithm
│   ├── compare.py          perbandingan SA vs GA (30 replikasi, uji Mann-Whitney)
│   ├── param_analysis.py   analisis pengaruh parameter
│   └── scenarios.py        skenario data simulasi, ukuran masalah, anggaran evaluasi
├── app/
│   ├── main.py             rute aplikasi web (FastAPI)
│   ├── core.py             data & model yang dipakai bersama
│   ├── ews_service.py      logika peringatan dini (peluang, alarm, pendorong sinyal, episode)
│   ├── templates/          halaman (Jinja2)
│   └── static/             Tailwind, Alpine.js, ECharts (lokal, tanpa internet)
├── data/processed/         dataset siap pakai
└── results/                hasil eksperimen (CSV)
```

## Instalasi

Butuh Python 3.10 atau lebih baru.

```bash
git clone <URL repositori ini> ews-sa-ga
cd ews-sa-ga
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Menjalankan aplikasi

```bash
uvicorn app.main:app
```

Buka http://127.0.0.1:8000. Dataset olahan dan hasil eksperimen sudah disertakan, jadi aplikasi langsung bisa dipakai.

| Kelompok | Halaman | Isi |
|---|---|---|
| Pemantauan EWS | Ringkasan | Status terkini (Normal/Waspada), peluang tekanan, pendorong sinyal, kondisi pasar |
| | Sinyal & Riwayat | Peluang harian sejak 2020, Indeks Tekanan Pasar, episode tekanan dan peringatan dini |
| | Indikator Pasar | Kurs USD/IDR, IHSG, VIX, yield AS, indeks dolar AS, Brent |
| Model & Metodologi | Model Peringatan | Masalah seleksi variabel, kinerja model terpilih vs model penuh, koefisien |
| | Simulated Annealing | Atur parameter, jalankan, lihat konvergensi BIC, suhu, dan tingkat penerimaan |
| | Genetic Algorithm | Atur parameter, jalankan, lihat konvergensi BIC dan keragaman populasi |
| | Perbandingan SA vs GA | 30 replikasi, uji Mann-Whitney, kurva konvergensi rata-rata |
| | Parameter & Skenario | Pengaruh parameter, validasi data simulasi, skenario anggaran |
| | Panduan | Petunjuk penggunaan lengkap |

## Menjalankan ulang eksperimen (opsional)

```bash
python src/sa.py                 # satu run SA
python src/ga.py                 # satu run GA
python src/compare.py            # sekitar 3 menit
python src/param_analysis.py     # sekitar 6 menit
python src/scenarios.py          # sekitar 3 menit
```

Memperbarui data membutuhkan kunci FRED API (gratis) di berkas `.env` (`FRED_API_KEY=...`), serta
berkas CSV USD/IDR dan IHSG dari Investing.com di `data/raw/`. Lalu jalankan `python src/fetch_data.py`
dan `python src/prepare_data.py`.

## Sumber data

- FRED, Federal Reserve Bank of St. Louis: VIXCLS, DTWEXBGS, DGS10, DCOILBRENTEU.
- Investing.com: kurs USD/IDR dan indeks IHSG (Jakarta Stock Exchange Composite Index), diunduh manual.

## Rujukan utama

- Hu, J., & Cai, J. (2017). Internet credit risk scoring based on simulated annealing and genetic algorithm. *Proceedings of AMMSA 2017*, Advances in Intelligent Systems Research 141, 373-377. https://doi.org/10.2991/ammsa-17.2017.84
- Kirkpatrick, Gelatt & Vecchi (1983). Optimization by Simulated Annealing. *Science*. https://doi.org/10.1126/science.220.4598.671
- Holland (1992). *Adaptation in Natural and Artificial Systems*. MIT Press. https://doi.org/10.7551/mitpress/1090.001.0001
