"""
prepare_data.py
Tahap 2: mengolah data mentah menjadi dataset siap model.

Alur:
  1. Baca 6 seri harian dari data/raw/.
  2. Selaraskan ke kalender bursa Indonesia (tanggal-tanggal yang ada di ihsg.csv).
     Data global (FRED) memakai nilai hari bursa AS SEBELUMNYA (t-1), karena
     bursa AS tutup setelah bursa Indonesia tutup -> mencegah kebocoran informasi.
  3. Bentuk kandidat variabel (fitur): perubahan 5 & 20 hari, volatilitas, drawdown,
     masing-masing juga dalam versi lag 5 hari.
  4. Hitung Indeks Tekanan Pasar (ITP) dan tandai hari tekanan
     (ITP > persentil ke-95 dari periode latih).
  5. Buat target: 1 jika ada hari tekanan dalam 10 hari bursa ke depan.
  6. Simpan ke data/processed/dataset.csv dan cetak ringkasan.

Cara menjalankan:
    python src/prepare_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

# ---------------- Pengaturan (keputusan rancangan) ----------------
PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
OUT_DIR = PROJECT_DIR / "data" / "processed"

TRAIN_END = "2019-12-31"   # data latih s.d. akhir 2019, data uji 2020 s.d. sekarang
PERCENTILE = 95            # hari tekanan: ITP di atas persentil ke-95 (dihitung dari data latih)
HORIZON = 10               # target: tekanan terjadi dalam 10 hari bursa ke depan
LAGS = [0, 5]              # setiap fitur dipakai apa adanya (lag 0) dan 5 hari sebelumnya
MIN_HISTORY = 250          # minimal ±1 tahun data sebelum z-score dihitung


def load(name: str) -> pd.Series:
    """Baca satu file CSV mentah (kolom: date, <nama>) menjadi Series bertanggal."""
    df = pd.read_csv(RAW_DIR / f"{name}.csv", parse_dates=["date"])
    s = df.set_index("date")[name].astype(float).dropna()
    return s[~s.index.duplicated(keep="last")].sort_index()


def align_previous_day(s: pd.Series, calendar: pd.DatetimeIndex) -> pd.Series:
    """Untuk setiap tanggal t di kalender, ambil nilai terakhir seri global
    yang tanggalnya SEBELUM t (bukan sama dengan t)."""
    left = pd.DataFrame({"date": calendar})
    right = s.rename("value").reset_index()
    merged = pd.merge_asof(left, right, on="date", allow_exact_matches=False)
    return pd.Series(merged["value"].to_numpy(), index=calendar, name=s.name)


def expanding_z(x: pd.Series) -> pd.Series:
    """z-score yang hanya memakai data masa lalu s.d. hari itu (tanpa melihat masa depan)."""
    mean = x.expanding(min_periods=MIN_HISTORY).mean()
    std = x.expanding(min_periods=MIN_HISTORY).std()
    return (x - mean) / std


def main() -> None:
    # ---- 1-2. Baca dan selaraskan ----
    ihsg = load("ihsg")
    calendar = ihsg.index                                     # hari bursa Indonesia
    usdidr = load("usdidr").reindex(calendar, method="ffill")  # kurs: nilai terakhir s.d. hari t
    glob = {n: align_previous_day(load(n), calendar)
            for n in ["vix", "dolar_as", "yield_as10", "brent"]}

    px = pd.DataFrame({"ihsg": ihsg, "usdidr": usdidr, **glob}, index=calendar)
    lr = np.log(px[["ihsg", "usdidr", "dolar_as", "brent"]]).diff()   # log-return harian

    # ---- 3. Fitur dasar (16 buah) ----
    f = pd.DataFrame(index=calendar)
    for k in ["usdidr", "ihsg", "brent", "dolar_as"]:
        f[f"{k}_ret5"] = np.log(px[k]).diff(5)      # perubahan 5 hari (log)
        f[f"{k}_ret20"] = np.log(px[k]).diff(20)    # perubahan 20 hari (log)
    for k in ["usdidr", "ihsg", "brent"]:
        f[f"{k}_vol20"] = lr[k].rolling(20).std()   # volatilitas 20 hari
    f["ihsg_drawdown"] = px["ihsg"] / px["ihsg"].rolling(250, min_periods=20).max() - 1
    f["vix_level"] = px["vix"]
    f["vix_chg5"] = px["vix"].diff(5)
    f["yield_as10_chg5"] = px["yield_as10"].diff(5)    # perubahan dalam poin persen
    f["yield_as10_chg20"] = px["yield_as10"].diff(20)

    # Tambah versi lag: nilai fitur k hari bursa sebelumnya
    feats = pd.concat({f"{c}_lag{L}": f[c].shift(L) for c in f.columns for L in LAGS}, axis=1)

    # ---- 4. Indeks Tekanan Pasar (ITP) ----
    # Komponen dibuat searah "makin besar = makin tertekan":
    #   Rupiah melemah (ret5 naik), IHSG turun (-ret5), volatilitas IHSG naik.
    itp = (expanding_z(f["usdidr_ret5"])
           + expanding_z(-f["ihsg_ret5"])
           + expanding_z(f["ihsg_vol20"]))
    threshold = np.nanpercentile(itp[itp.index <= TRAIN_END], PERCENTILE)
    stress = (itp > threshold).astype(float).where(itp.notna())

    # ---- 5. Target: ada hari tekanan di t+1 ... t+HORIZON ----
    future = pd.concat([stress.shift(-h) for h in range(1, HORIZON + 1)], axis=1)
    target = future.max(axis=1, skipna=False)          # NaN untuk 10 hari terakhir (belum diketahui)

    # ---- 6. Gabungkan, buang masa pemanasan, simpan ----
    data = pd.concat([pd.DataFrame({"itp": itp, "stress": stress, "target": target}), feats], axis=1)
    data["split"] = np.where(data.index <= TRAIN_END, "train", "test")
    data = data.dropna(subset=list(feats.columns) + ["itp"])     # baris yang fiturnya belum lengkap
    data.index.name = "date"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUT_DIR / "dataset.csv", float_format="%.6g")

    # ---- Ringkasan ----
    known = data.dropna(subset=["target"])
    print(f"Dataset: {len(data)} hari bursa | {data.index.min().date()} s.d. {data.index.max().date()}")
    print(f"Kandidat variabel: {feats.shape[1]} ({f.shape[1]} fitur dasar x {len(LAGS)} lag)")
    print(f"Ambang ITP (persentil {PERCENTILE} data latih): {threshold:.3f}")
    for sp in ["train", "test"]:
        d = known[known.split == sp]
        print(f"  {sp:<5}: {len(d)} hari | hari tekanan {int(d.stress.sum())} "
              f"| target=1: {d.target.mean():.1%}")
    print(f"  10 hari terakhir tanpa target (dipakai untuk status hari ini): {data.target.isna().sum()}")

    # Episode tekanan: hari tekanan yang berjarak <= 20 hari bursa dianggap satu episode
    sd = data.index[data.stress == 1]
    pos = data.index.get_indexer(sd)
    starts = [0] + [i for i in range(1, len(pos)) if pos[i] - pos[i - 1] > 20]
    ends = starts[1:] + [len(pos)]
    print(f"\nEpisode tekanan: {len(starts)}")
    for a, b in zip(starts, ends):
        seg = sd[a:b]
        print(f"  {seg[0].date()} s.d. {seg[-1].date()}  ({b - a} hari tekanan)")
    print(f"\nTersimpan: {(OUT_DIR / 'dataset.csv').relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
