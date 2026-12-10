"""
app/ews_service.py
Logika sistem peringatan dini (mirip "Service" di Laravel): model logit dengan variabel hasil
seleksi SA/GA dipakai untuk menghitung peluang tekanan pasar, alarm, pendorong sinyal, dan
riwayat episode. Halaman-halaman EWS hanya menampilkan hasil dari modul ini.
"""

from functools import lru_cache

import numpy as np
import pandas as pd

from app.core import (HORIZON_DAYS, RAW_DIR, auc, choose_cutoff, classify_metrics, fit_logit,
                      get_best_solution, get_data, predict_proba)

# Nama fitur dalam bahasa yang mudah dibaca pengguna EWS
FEATURE_LABELS = {
    "usdidr_ret5": "Perubahan kurs USD/IDR 5 hari",
    "usdidr_ret20": "Perubahan kurs USD/IDR 20 hari",
    "ihsg_ret5": "Return IHSG 5 hari",
    "ihsg_ret20": "Return IHSG 20 hari",
    "brent_ret5": "Perubahan harga minyak Brent 5 hari",
    "brent_ret20": "Perubahan harga minyak Brent 20 hari",
    "dolar_as_ret5": "Perubahan indeks dolar AS 5 hari",
    "dolar_as_ret20": "Perubahan indeks dolar AS 20 hari",
    "usdidr_vol20": "Volatilitas kurs USD/IDR 20 hari",
    "ihsg_vol20": "Volatilitas IHSG 20 hari",
    "brent_vol20": "Volatilitas minyak Brent 20 hari",
    "ihsg_drawdown": "Jarak IHSG dari puncak 1 tahun",
    "vix_level": "Tingkat VIX (ketakutan pasar global)",
    "vix_chg5": "Perubahan VIX 5 hari",
    "yield_as10_chg5": "Perubahan yield obligasi AS 10 th, 5 hari",
    "yield_as10_chg20": "Perubahan yield obligasi AS 10 th, 20 hari",
}

# Indikator pasar yang ditampilkan: (berkas di data/raw, nama, satuan, arah risiko)
# arah risiko +1 = kenaikan menambah tekanan, -1 = penurunan menambah tekanan, 0 = tidak jelas
MARKET = [
    ("usdidr", "Kurs USD/IDR", "Rp", +1),
    ("ihsg", "IHSG", "poin", -1),
    ("vix", "VIX", "poin", +1),
    ("yield_as10", "Yield obligasi AS 10 th", "%", +1),
    ("dolar_as", "Indeks dolar AS", "indeks", +1),
    ("brent", "Minyak Brent", "USD/barel", 0),
]


def feature_label(name: str) -> str:
    """'usdidr_ret5_lag5' -> 'Perubahan kurs USD/IDR 5 hari (5 hari bursa lalu)'."""
    base, lag = name.rsplit("_lag", 1)
    return FEATURE_LABELS.get(base, base) + (f" ({lag} hari bursa lalu)" if lag != "0" else "")


def fit_and_score(cols: np.ndarray) -> dict:
    """Estimasi logit di data latih dengan kolom terpilih, lalu hitung peluang & metrik."""
    d = get_data()
    beta, _ = fit_logit(d["X_train"][:, cols], d["y_train"])
    p_tr = predict_proba(beta, d["X_train"][:, cols])
    p_te = predict_proba(beta, d["X_test"][:, cols])
    c = choose_cutoff(d["y_train"], p_tr)
    m = classify_metrics(d["y_test"], p_te, c)
    return {"beta": beta, "p_test": p_te, "p_latest": predict_proba(beta, d["X_latest"][:, cols]),
            "cutoff": c, "n_vars": len(cols),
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
            groups.append((start, a))
            start = b
    groups.append((start, pos[-1]))
    out = []
    for s, e in groups:
        window = np.flatnonzero(alarm[max(0, s - HORIZON_DAYS):s])
        lead = int(min(s, HORIZON_DAYS) - window[0]) if len(window) else 0
        out.append({"mulai": str(dates[s].date()), "selesai": str(dates[e].date()),
                    "hari_tekanan": int(stress[s:e + 1].sum()),
                    "terdeteksi": bool(len(window)), "hari_lebih_awal": lead})
    return out[::-1]                                   # terbaru di atas


@lru_cache
def get_ews() -> dict:
    """Semua angka untuk halaman Ringkasan dan Sinyal & Riwayat."""
    d = get_data()
    df = d["frame"]
    names = d["names"]
    best = get_best_solution()
    sel = np.array([names.index(v) for v in best["variables"]]) if best else np.arange(d["k"])
    chosen, full = fit_and_score(sel), fit_and_score(np.arange(d["k"]))
    cutoff = chosen["cutoff"]

    # Deret waktu periode uji (2020-) + hari-hari terakhir yang targetnya belum diketahui
    dates = d["dates_test"].append(d["dates_latest"])
    p = np.concatenate([chosen["p_test"], chosen["p_latest"]])
    stress = df.loc[dates, "stress"].to_numpy().astype(int)
    itp = df.loc[dates, "itp"].to_numpy()
    alarm = p >= cutoff

    # Ambang ITP: titik di antara ITP tertinggi hari normal dan ITP terendah hari tekanan
    itp_threshold = float((df.loc[df.stress == 0, "itp"].max() + df.loc[df.stress == 1, "itp"].min()) / 2)

    # Pendorong sinyal hari terakhir: kontribusi variabel = beta_j * x_j (skala log-odds).
    # Lag 0 dan lag 5 dari indikator yang sama dijumlahkan, karena keduanya sangat berkorelasi
    # sehingga kontribusi masing-masing bisa besar tetapi saling meniadakan.
    x_last = d["X_latest"][-1, sel]
    by_base: dict[str, float] = {}
    for j, b, x in zip(sel, chosen["beta"][1:], x_last):
        base = names[j].rsplit("_lag", 1)[0]
        by_base[base] = by_base.get(base, 0.0) + float(b * x)
    contrib = sorted(({"indikator": base, "label": FEATURE_LABELS.get(base, base), "kontribusi": v}
                      for base, v in by_base.items()), key=lambda r: abs(r["kontribusi"]), reverse=True)

    stress_pos = np.flatnonzero(df["stress"].to_numpy() == 1)
    days_since_stress = int(len(df) - 1 - stress_pos[-1]) if len(stress_pos) else None
    last_stress_date = str(df.index[stress_pos[-1]].date()) if len(stress_pos) else None

    metric_keys = ["n_vars", "auc_train", "auc_test", "cutoff", "sensitivitas", "spesifisitas", "presisi"]
    episodes = stress_episodes(stress[:len(d["dates_test"])], alarm[:len(d["dates_test"])], d["dates_test"])
    return {
        "from_search": best is not None,
        "horizon": HORIZON_DAYS,
        "cutoff": cutoff,
        "itp_threshold": itp_threshold,
        "latest": {
            "date": str(dates[-1].date()), "p": float(p[-1]), "alarm": bool(alarm[-1]),
            "p_5d_ago": float(p[-6]), "ratio": float(p[-1] / cutoff),
            "itp": float(itp[-1]), "stress_today": bool(stress[-1]),
            "alarms_20d": int(alarm[-20:].sum()),
            "days_since_stress": days_since_stress, "last_stress_date": last_stress_date,
        },
        "series": {"dates": [str(x.date()) for x in dates], "p": [float(v) for v in p],
                   "itp": [float(v) for v in itp], "stress": [int(v) for v in stress]},
        "contrib": contrib,
        "coefs": sorted(({"variabel": names[j], "label": feature_label(names[j]), "beta": float(b)}
                         for j, b in zip(sel, chosen["beta"][1:])), key=lambda r: abs(r["beta"]), reverse=True),
        "episodes": episodes,
        "metrics": {"terpilih": {k: float(chosen[k]) for k in metric_keys},
                    "penuh": {k: float(full[k]) for k in metric_keys}},
    }


@lru_cache
def get_market() -> list[dict]:
    """Nilai terakhir, perubahan 5 & 20 hari, dan deret 1 tahun untuk tiap indikator pasar."""
    out = []
    for key, name, unit, risk in MARKET:
        f = RAW_DIR / f"{key}.csv"
        if not f.exists():
            continue
        s = pd.read_csv(f, parse_dates=["date"], index_col="date")[key].dropna()
        last = s.iloc[-1]
        chg = lambda n: float(s.iloc[-1] - s.iloc[-1 - n]) if unit == "%" else float(last / s.iloc[-1 - n] - 1)
        tail = s.iloc[-250:]
        out.append({"key": key, "name": name, "unit": unit, "risk": risk,
                    "date": str(s.index[-1].date()), "value": float(last),
                    "chg5": chg(5), "chg20": chg(20), "is_pct_point": unit == "%",
                    "min_1y": float(tail.min()), "max_1y": float(tail.max()),
                    "series": [[str(i.date()), float(v)] for i, v in tail.items()]})
    return out


def get_data_terakhir(n: int = 30) -> dict:
    """Tabel n hari bursa terakhir untuk halaman Pembaruan Data di lab: harga penutupan tiap indikator pasar,
    perubahan dari hari bursa sebelumnya, Indeks Tekanan Pasar, peluang tekanan, dan status.

    Tanggal mengikuti hari bursa IHSG (sama dengan deret EWS). Pasar global kadang libur pada hari bursa
    Indonesia; nilainya lalu diisi dengan penutupan terakhir yang tersedia dan ditandai "isi" = True,
    supaya tabel tidak tampak seolah ada data baru pada hari itu.
    """
    e = get_ews()
    tgl = pd.to_datetime(e["series"]["dates"][-(n + 1):])          # satu hari ekstra untuk menghitung perubahan
    kolom, nilai = [], {}
    for key, name, unit, risk in MARKET:
        f = RAW_DIR / f"{key}.csv"
        if not f.exists():
            continue
        s = pd.read_csv(f, parse_dates=["date"], index_col="date")[key].dropna().sort_index()
        ada = s.reindex(tgl)                                          # nilai asli pada tanggal itu (bisa kosong)
        isi = s.reindex(tgl, method="ffill")                          # penutupan terakhir yang tersedia
        kolom.append({"key": key, "name": name, "unit": unit, "risk": risk})
        nilai[key] = (isi, ada.isna())

    sr = e["series"]
    i0 = len(sr["dates"]) - len(tgl)
    baris = []
    for i in range(1, len(tgl)):                                      # baris 0 hanya pembanding
        r = {"date": str(tgl[i].date()), "p": sr["p"][i0 + i], "alarm": sr["p"][i0 + i] >= e["cutoff"],
             "itp": sr["itp"][i0 + i], "stress": bool(sr["stress"][i0 + i]), "pasar": {}}
        for k in kolom:
            isi, kosong = nilai[k["key"]]
            v, v0 = isi.iloc[i], isi.iloc[i - 1]
            if pd.isna(v):
                r["pasar"][k["key"]] = None
                continue
            ubah = (v - v0) if k["unit"] == "%" else (v / v0 - 1 if v0 else 0.0)
            r["pasar"][k["key"]] = {"v": float(v), "ubah": None if pd.isna(v0) else float(ubah),
                                    "isi": bool(kosong.iloc[i])}
        baris.append(r)
    baris.reverse()                                                   # terbaru di atas
    return {"kolom": kolom, "baris": baris, "cutoff": e["cutoff"], "itp_threshold": e["itp_threshold"]}
