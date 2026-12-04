"""
app/statistik.py
Analisis lanjutan hasil 30 replikasi SA dan GA (results/compare_runs.csv) untuk halaman Perbandingan.

Isi:
1. wilson()              selang kepercayaan 95% untuk proporsi keberhasilan
2. uji_fisher()          uji eksak Fisher untuk selisih dua proporsi keberhasilan
3. a12()                 ukuran efek A12 Vargha-Delaney (pelengkap uji Mann-Whitney)
4. kurva_berhasil()      peluang sudah mencapai BIC* pada setiap anggaran evaluasi
5. frekuensi_variabel()  seberapa sering tiap kandidat terpilih di semua run (kestabilan seleksi)
6. keragaman_solusi()    berapa solusi akhir yang berbeda dan seberapa jauh dari solusi terbaik

Semua fungsi menerima DataFrame runs (satu baris = satu run) sehingga mudah diuji terpisah.
"""

import numpy as np
import pandas as pd

Z95 = 1.959964


# ----------------------------------------------------------------------
# 1-3. Proporsi dan ukuran efek
# ----------------------------------------------------------------------
def wilson(k: int, n: int, z: float = Z95) -> dict:
    """Selang Wilson untuk proporsi k/n. Lebih tepat daripada p +/- 1,96*SE ketika n kecil
    atau p dekat 0 atau 1 (selang normal biasa bisa keluar dari [0, 1])."""
    p = k / n
    pusat = (p + z * z / (2 * n)) / (1 + z * z / n)
    lebar = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {"k": int(k), "n": int(n), "p": p, "lo": max(0.0, pusat - lebar), "hi": min(1.0, pusat + lebar)}


def uji_fisher(k1: int, n1: int, k2: int, n2: int) -> float:
    """p-value dua sisi uji eksak Fisher pada tabel 2x2 (berhasil/gagal x SA/GA)."""
    from scipy.stats import fisher_exact
    return float(fisher_exact([[k1, n1 - k1], [k2, n2 - k2]], alternative="two-sided")[1])


def a12(x, y) -> float:
    """A12 Vargha-Delaney = P(X > Y) + 0,5 P(X = Y) untuk X dari kelompok 1 dan Y dari kelompok 2.
    0,5 berarti tidak ada kecenderungan; 1 berarti X selalu lebih besar.
    Dihitung lewat semua pasangan (30 x 30 = 900 pasangan, ringan)."""
    x, y = np.asarray(x, float)[:, None], np.asarray(y, float)[None, :]
    return float(((x > y).mean() + 0.5 * (x == y).mean()))


def besar_efek(a: float) -> str:
    """Kategori Vargha-Delaney (2000) berdasarkan jarak A12 dari 0,5."""
    d = abs(a - 0.5)
    return "diabaikan" if d < 0.06 else "kecil" if d < 0.14 else "sedang" if d < 0.21 else "besar"


# ----------------------------------------------------------------------
# 4. Peluang berhasil menurut anggaran evaluasi
# ----------------------------------------------------------------------
def kurva_berhasil(runs: pd.DataFrame, anggaran: int, langkah: int = 25) -> dict:
    """Untuk tiap anggaran e: proporsi run yang SUDAH mencapai BIC* paling lambat di evaluasi ke-e.
    Run yang berhasil mencapai BIC* tepat pada eval_to_best; run yang gagal tidak pernah mencapainya.
    Ini kurva ECDF waktu-ke-target yang lazim dipakai untuk membandingkan metaheuristik."""
    grid = np.arange(0, anggaran + 1, langkah)
    out = {"eval": grid.tolist()}
    titik = {}
    for algo, g in runs.groupby("algo"):
        waktu = np.sort(g.loc[g["success"], "eval_to_best"].to_numpy())
        n = len(g)
        out[algo] = (np.searchsorted(waktu, grid, side="right") / n).tolist()
        # Anggaran saat separuh run sudah berhasil (None bila keberhasilan akhir < 50%)
        separuh = int(waktu[int(np.ceil(n / 2)) - 1]) if len(waktu) >= np.ceil(n / 2) else None
        titik[algo] = {"separuh": separuh,
                       "pada": {e: float((waktu <= e).sum() / n) for e in (1000, 2000, 3000, anggaran)}}
    out["titik"] = titik
    return out


# ----------------------------------------------------------------------
# 5. Kestabilan seleksi variabel
# ----------------------------------------------------------------------
def matriks_solusi(runs: pd.DataFrame) -> np.ndarray:
    """Kolom solution ('1101...') -> matriks 0/1 berukuran (jumlah run x jumlah kandidat)."""
    return np.array([[c == "1" for c in s] for s in runs["solution"]], dtype=int)


def frekuensi_variabel(runs: pd.DataFrame, names: list[str], label) -> list[dict]:
    """Persentase run yang memilih tiap kandidat, per algoritma dan gabungan.
    Diurutkan dari yang paling sering terpilih."""
    M = matriks_solusi(runs)
    terbaik = M[runs["bic"].to_numpy().argmin()]
    baris = []
    for j, nama in enumerate(names):
        r = {"variabel": nama, "label": label(nama), "di_terbaik": bool(terbaik[j]),
             "semua": float(M[:, j].mean())}
        for algo in ("SA", "GA"):
            r[algo] = float(M[(runs["algo"] == algo).to_numpy(), j].mean())
        baris.append(r)
    return sorted(baris, key=lambda r: (-r["semua"], r["variabel"]))


# ----------------------------------------------------------------------
# 6. Keragaman solusi akhir
# ----------------------------------------------------------------------
def keragaman_solusi(runs: pd.DataFrame, names: list[str], label, maks_baris: int = 6) -> dict:
    """Jarak Hamming tiap run ke solusi terbaik (= jumlah kandidat yang berbeda statusnya),
    banyaknya solusi akhir yang berbeda, dan daftar solusi yang paling sering ditemukan."""
    M = matriks_solusi(runs)
    i_best = runs["bic"].to_numpy().argmin()
    terbaik = M[i_best]
    jarak = (M != terbaik).sum(axis=1)
    kelas = ["0", "1", "2", "3", "4+"]
    kelompok = np.minimum(jarak, 4)

    per_algo = {}
    for algo in ("SA", "GA"):
        m = (runs["algo"] == algo).to_numpy()
        per_algo[algo] = {
            "berbeda": int(runs.loc[m, "solution"].nunique()),
            "jarak": [int((kelompok[m] == i).sum()) for i in range(5)],
            "rata_jarak_gagal": float(jarak[m & (jarak > 0)].mean()) if (m & (jarak > 0)).any() else 0.0,
        }

    # Solusi yang paling sering ditemukan, dengan perbedaannya terhadap solusi terbaik
    bic_star = float(runs["bic"].min())
    daftar = []
    for sol, g in runs.groupby("solution"):
        v = np.array([c == "1" for c in sol], dtype=int)
        tambah = [label(names[j]) for j in np.flatnonzero((v == 1) & (terbaik == 0))]
        kurang = [label(names[j]) for j in np.flatnonzero((v == 0) & (terbaik == 1))]
        daftar.append({"bic": float(g["bic"].iloc[0]), "selisih": float(g["bic"].iloc[0] - bic_star),
                       "n_vars": int(v.sum()), "jarak": int((v != terbaik).sum()),
                       "SA": int((g["algo"] == "SA").sum()), "GA": int((g["algo"] == "GA").sum()),
                       "tambah": tambah, "kurang": kurang})
    daftar.sort(key=lambda r: (-(r["SA"] + r["GA"]), r["bic"]))

    return {"kelas": kelas, "per_algo": per_algo, "jumlah_berbeda": int(runs["solution"].nunique()),
            "solusi": daftar[:maks_baris], "sisa": max(0, len(daftar) - maks_baris)}


# ----------------------------------------------------------------------
# Gabungan untuk halaman Perbandingan
# ----------------------------------------------------------------------
def analisis_lanjut(runs: pd.DataFrame, names: list[str], label) -> dict:
    sa, ga = runs[runs.algo == "SA"], runs[runs.algo == "GA"]
    k_sa, k_ga = int(sa["success"].sum()), int(ga["success"].sum())
    anggaran = int(runs["n_eval_used"].max())
    a_eval, a_bic = a12(sa["eval_to_best"], ga["eval_to_best"]), a12(sa["bic"], ga["bic"])
    return {
        "berhasil": {"SA": wilson(k_sa, len(sa)), "GA": wilson(k_ga, len(ga)),
                     "fisher_p": uji_fisher(k_sa, len(sa), k_ga, len(ga))},
        "efek": {"eval": {"a12": a_eval, "besar": besar_efek(a_eval)},
                 "bic": {"a12": a_bic, "besar": besar_efek(a_bic)}},
        "kurva_berhasil": kurva_berhasil(runs, anggaran),
        "anggaran": anggaran,
        "frekuensi": frekuensi_variabel(runs, names, label),
        "keragaman": keragaman_solusi(runs, names, label),
    }


# ======================================================================
# Evaluasi peringatan dini (halaman Model Peringatan)
# ======================================================================
# Tiga tingkat penilaian, karena tekanan pasar cenderung berlanjut beberapa hari:
#   1. semua hari uji        : ukuran baku (AUC, sensitivitas, spesifisitas, presisi)
#   2. hari tenang           : hanya hari tanpa tekanan dalam 10 hari terakhir, jadi tekanan yang sedang
#                              berlangsung tidak ikut "menolong" model. Inilah ujian peringatan dini sesungguhnya.
#   3. episode tekanan       : apakah awal setiap episode didahului alarm, dan berapa hari sebelumnya
# Model dibandingkan dengan dua pembanding sederhana: ITP hari ini saja, dan aturan persistensi
# ("ada hari tekanan dalam 10 hari terakhir").
def evaluasi_peringatan(d: dict, terpilih: np.ndarray, horizon: int = 10) -> dict:
    from app.core import auc, choose_cutoff, classify_metrics, fit_logit, predict_proba

    fr = d["frame"]
    tr = fr[(fr["split"] == "train") & fr["target"].notna()]
    te = fr[(fr["split"] == "test") & fr["target"].notna()]
    Xtr, ytr, Xte, yte = d["X_train"], d["y_train"], d["X_test"], d["y_test"]
    if len(tr) != len(ytr) or len(te) != len(yte):
        raise ValueError("Baris dataset.csv tidak cocok dengan data model")

    # Skor setiap model di data latih dan uji
    skor = {}
    for nama, idx in [("terpilih", np.flatnonzero(terpilih)), ("penuh", np.arange(Xtr.shape[1]))]:
        b, _ = fit_logit(Xtr[:, idx], ytr)
        skor[nama] = (predict_proba(b, Xtr[:, idx]), predict_proba(b, Xte[:, idx]))
    mu, sd = tr["itp"].mean(), tr["itp"].std()
    z_tr, z_te = ((tr["itp"] - mu) / sd).to_numpy()[:, None], ((te["itp"] - mu) / sd).to_numpy()[:, None]
    b1, _ = fit_logit(z_tr, ytr)
    skor["itp"] = (predict_proba(b1, z_tr), predict_proba(b1, z_te))
    tekanan = fr["stress"].fillna(0).astype(int)
    baru_ini = tekanan.rolling(horizon, min_periods=1).max()          # 1 bila ada tekanan dalam 10 hari terakhir
    skor["persistensi"] = (baru_ini.loc[tr.index].to_numpy(float), baru_ini.loc[te.index].to_numpy(float))
    ambang = {n: float(choose_cutoff(ytr, s[0])) for n, s in skor.items()}

    def ukuran(y, s, c):
        m = classify_metrics(y, s, c)
        return {"sensitivitas": float(m["sensitivitas"]), "spesifisitas": float(m["spesifisitas"]),
                "presisi": float(m["presisi"])}

    # 1. Semua hari uji
    semua = [{"kunci": n, "auc_latih": float(auc(ytr, s[0])), "auc_uji": float(auc(yte, s[1])),
              "ambang": ambang[n], **ukuran(yte, s[1], ambang[n])} for n, s in skor.items()]

    # 2. Hari tenang
    tenang = baru_ini.loc[te.index].to_numpy() == 0
    hari_tenang = {"n": int(tenang.sum()), "positif": int(yte[tenang].sum()), "rasio": float(yte[tenang].mean()),
                   "baris": [{"kunci": n, "auc": float(auc(yte[tenang], skor[n][1][tenang])),
                              **ukuran(yte[tenang], skor[n][1][tenang], ambang[n])}
                             for n in ("terpilih", "penuh", "itp")]}

    # 3. Episode: hari tekanan pertama setelah sedikitnya 10 hari bursa tanpa tekanan
    tgl = tr.index.append(te.index)
    st = tekanan.loc[tgl]
    p_all = {n: pd.Series(np.r_[skor[n][0], skor[n][1]], index=tgl) for n in ("terpilih", "itp")}
    awal = [t for i, t in enumerate(st.index)
            if t >= te.index[0] and st.iloc[i] == 1 and st.iloc[max(0, i - horizon):i].sum() == 0]
    episode = []
    for t in awal:
        i = tgl.get_loc(t)
        r = {"awal": str(t.date()), "p_sebelum": float(p_all["terpilih"].iloc[i - 1])}
        for n in ("terpilih", "itp"):
            jendela = p_all[n].iloc[max(0, i - horizon):i].to_numpy()      # 1 sampai 10 hari bursa sebelumnya
            kena = np.flatnonzero(jendela >= ambang[n])
            r[n] = {"terdeteksi": bool(len(kena)), "tenggang": int(len(jendela) - kena[0]) if len(kena) else 0}
        episode.append(r)

    def ringkas_ep(n):
        t = [e[n]["tenggang"] for e in episode if e[n]["terdeteksi"]]
        return {"terdeteksi": len(t), "median_tenggang": float(np.median(t)) if t else 0.0,
                "tenggang_5_lebih": int(sum(x >= 5 for x in t)), "tenggang_1": int(sum(x == 1 for x in t))}

    # Beban alarm model terpilih di data uji
    al = (skor["terpilih"][1] >= ambang["terpilih"]).astype(int)
    stu = st.loc[te.index].to_numpy()
    periode, mulai = [], None
    for i, v in enumerate(al):
        if v and mulai is None:
            mulai = i
        if mulai is not None and (not v or i == len(al) - 1):
            periode.append((mulai, i if v else i - 1)); mulai = None
    tepat = [bool(stu[a:min(len(stu), b + horizon + 1)].any()) for a, b in periode]

    # Kalibrasi: lima kelompok sama besar menurut peluang
    s_te = skor["terpilih"][1]
    kel = pd.qcut(pd.Series(s_te), 5, labels=False, duplicates="drop")
    kalibrasi = [{"rata_p": float(s_te[kel == g].mean()), "frekuensi": float(yte[kel == g].mean()), "n": int((kel == g).sum())}
                 for g in sorted(kel.unique())]
    brier = float(np.mean((s_te - yte) ** 2)); brier_ref = float(np.mean((ytr.mean() - yte) ** 2))

    return {"rasio_uji": float(yte.mean()), "n_uji": int(len(yte)), "semua": semua, "hari_tenang": hari_tenang,
            "episode": episode, "ringkas_episode": {n: ringkas_ep(n) for n in ("terpilih", "itp")},
            "alarm": {"porsi_hari": float(al.mean()), "periode": len(periode), "diikuti": int(sum(tepat)),
                      "tidak_diikuti": int(len(tepat) - sum(tepat)),
                      "median_lama": float(np.median([b - a + 1 for a, b in periode])) if periode else 0.0},
            "kalibrasi": kalibrasi, "brier": brier, "brier_ref": brier_ref, "brier_skill": 1 - brier / brier_ref,
            "periode_uji": [str(te.index[0].date()), str(te.index[-1].date())]}
