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

    # Kepekaan terhadap bobot theta pada fungsi kerugian ambang (Alessi & Detken 2011):
    #   L(theta) = theta x proporsi tekanan terlewat + (1 - theta) x proporsi alarm palsu.
    # Untuk tiap theta, ambang dipilih ulang di DATA LATIH (seperti model aslinya), lalu dinilai di data uji.
    # Kegunaan = min(theta, 1 - theta) - L: berapa kerugian yang dihemat dibanding mengabaikan model.
    s_tr_t, s_te_t = skor["terpilih"]
    i_awal = [tgl.get_loc(pd.Timestamp(e["awal"])) for e in episode]
    theta = []
    for th in np.round(np.arange(0.10, 0.901, 0.05), 2):
        c = float(choose_cutoff(ytr, s_tr_t, mu=float(th)))
        alarm_t = s_te_t >= c
        tp = int(np.sum(alarm_t & (yte == 1))); fn = int(np.sum(~alarm_t & (yte == 1)))
        fp = int(np.sum(alarm_t & (yte == 0))); tn = int(np.sum(~alarm_t & (yte == 0)))
        rugi = th * fn / max(tp + fn, 1) + (1 - th) * fp / max(fp + tn, 1)
        tenggang = []
        for i in i_awal:
            jendela = p_all["terpilih"].iloc[max(0, i - horizon):i].to_numpy()
            kena = np.flatnonzero(jendela >= c)
            if len(kena):
                tenggang.append(int(len(jendela) - kena[0]))
        theta.append({"theta": float(th), "ambang": c, "tp": tp, "fn": fn, "fp": fp, "tn": tn,
                      "sensitivitas": tp / max(tp + fn, 1), "spesifisitas": tn / max(fp + tn, 1),
                      "presisi": tp / max(tp + fp, 1), "porsi_alarm": float(alarm_t.mean()),
                      "kerugian": float(rugi), "kegunaan": float(min(th, 1 - th) - rugi),
                      "episode": len(tenggang), "median_tenggang": float(np.median(tenggang)) if tenggang else 0.0})

    return {"rasio_uji": float(yte.mean()), "n_uji": int(len(yte)), "semua": semua, "hari_tenang": hari_tenang,
            "theta": theta, "ambang_terpilih": ambang["terpilih"],
            "episode": episode, "ringkas_episode": {n: ringkas_ep(n) for n in ("terpilih", "itp")},
            "alarm": {"porsi_hari": float(al.mean()), "periode": len(periode), "diikuti": int(sum(tepat)),
                      "tidak_diikuti": int(len(tepat) - sum(tepat)),
                      "median_lama": float(np.median([b - a + 1 for a, b in periode])) if periode else 0.0},
            "kalibrasi": kalibrasi, "brier": brier, "brier_ref": brier_ref, "brier_skill": 1 - brier / brier_ref,
            "periode_uji": [str(te.index[0].date()), str(te.index[-1].date())]}


# ======================================================================
# Uji statistik tambahan (halaman Model Peringatan)
# ======================================================================
# Data harian dengan target 10 hari ke depan saling tumpang tindih, sehingga pengamatan tidak independen.
# Uji di bawah memperhitungkan hal itu:
#   1. Selang AUC dengan block bootstrap (blok hari bursa berurutan) dan uji selisih model vs ITP saja
#   2. Galat baku koefisien Newey-West (HAC), VIF, dan uji Wald gabungan per indikator
#   4. Uji kalibrasi: intersep dan kemiringan kalibrasi di data uji (galat baku HAC)
# (Nomor 3, kestabilan seleksi, dihitung terpisah oleh src/stabilitas.py karena butuh banyak run GA.)
def _auc_rank(y, s):
    from scipy.stats import rankdata
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def _indeks_blok(n, panjang, rng):
    """Block bootstrap melingkar: gabungan blok berurutan sepanjang `panjang` dengan titik awal acak."""
    k = int(np.ceil(n / panjang))
    awal = rng.integers(0, n, k)
    return (awal[:, None] + np.arange(panjang)[None, :]).ravel()[:n] % n


def uji_tambahan(d: dict, terpilih: np.ndarray, label, B: int = 1000, blok: int = 20, lag_hac: int = 20,
                 horizon: int = 10, seed: int = 1) -> dict:
    import statsmodels.api as sm
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    from app.core import fit_logit, predict_proba

    fr = d["frame"]
    tr = fr[(fr["split"] == "train") & fr["target"].notna()]
    te = fr[(fr["split"] == "test") & fr["target"].notna()]
    Xtr, ytr, Xte, yte = d["X_train"], d["y_train"], d["X_test"], d["y_test"]
    idx = np.flatnonzero(terpilih)
    nama = [d["names"][j] for j in idx]

    b, _ = fit_logit(Xtr[:, idx], ytr)
    p_te = predict_proba(b, Xte[:, idx])
    mu, sd = tr["itp"].mean(), tr["itp"].std()
    z_tr, z_te = ((tr["itp"] - mu) / sd).to_numpy()[:, None], ((te["itp"] - mu) / sd).to_numpy()[:, None]
    b1, _ = fit_logit(z_tr, ytr)
    q_te = predict_proba(b1, z_te)
    tenang = fr["stress"].fillna(0).astype(int).rolling(horizon, min_periods=1).max().loc[te.index].to_numpy() == 0

    # ---------- 1. Block bootstrap AUC ----------
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(B):
        i = _indeks_blok(len(yte), blok, rng)
        y, t = yte[i], tenang[i]
        bs.append((_auc_rank(y, p_te[i]), _auc_rank(y, q_te[i]), _auc_rank(y[t], p_te[i][t]), _auc_rank(y[t], q_te[i][t])))
    bs = np.array(bs)

    def selang(v):
        lo, hi = np.nanpercentile(v, [2.5, 97.5])
        return [float(lo), float(hi)]

    def p_dua_sisi(dif):
        q = float(np.nanmean(dif <= 0))
        return min(1.0, 2 * min(q, 1 - q))

    auc_boot = {
        "semua": {"model": _auc_rank(yte, p_te), "itp": _auc_rank(yte, q_te),
                  "ci_model": selang(bs[:, 0]), "ci_itp": selang(bs[:, 1]),
                  "ci_selisih": selang(bs[:, 0] - bs[:, 1]), "p": p_dua_sisi(bs[:, 0] - bs[:, 1])},
        "tenang": {"model": _auc_rank(yte[tenang], p_te[tenang]), "itp": _auc_rank(yte[tenang], q_te[tenang]),
                   "ci_model": selang(bs[:, 2]), "ci_itp": selang(bs[:, 3]),
                   "ci_selisih": selang(bs[:, 2] - bs[:, 3]), "p": p_dua_sisi(bs[:, 2] - bs[:, 3])},
    }
    auc_boot["semua"]["selisih"] = auc_boot["semua"]["model"] - auc_boot["semua"]["itp"]
    auc_boot["tenang"]["selisih"] = auc_boot["tenang"]["model"] - auc_boot["tenang"]["itp"]

    # ---------- 2. Koefisien: SE biasa vs HAC, VIF, uji Wald gabungan per indikator ----------
    Xs = sm.add_constant(Xtr[:, idx])
    biasa = sm.Logit(ytr, Xs).fit(disp=0)
    hac = sm.Logit(ytr, Xs).fit(disp=0, cov_type="HAC", cov_kwds={"maxlags": lag_hac})
    koef = []
    for j, n in enumerate(nama, start=1):
        koef.append({"variabel": n, "label": label(n), "beta": float(biasa.params[j]),
                     "se_biasa": float(biasa.bse[j]), "se_hac": float(hac.bse[j]),
                     "p_biasa": float(biasa.pvalues[j]), "p_hac": float(hac.pvalues[j]),
                     "vif": float(variance_inflation_factor(Xs, j))})
    koef.sort(key=lambda r: r["p_hac"])
    dasar = pd.Series([n.rsplit("_lag", 1)[0] for n in nama])
    wald = []
    for b_nama, g in dasar.groupby(dasar):
        R = np.zeros((len(g), Xs.shape[1]))
        R[np.arange(len(g)), g.index.to_numpy() + 1] = 1
        wald.append({"indikator": b_nama, "label": label(b_nama + "_lag0"), "df": len(g),
                     "p": float(hac.wald_test(R, scalar=True).pvalue)})
    wald.sort(key=lambda r: r["p"])
    kepekaan = {}
    for L in (10, 40):
        h = sm.Logit(ytr, Xs).fit(disp=0, cov_type="HAC", cov_kwds={"maxlags": L})
        kepekaan[L] = int((h.pvalues[1:] < 0.05).sum())

    # ---------- 4. Kalibrasi ----------
    lp = np.log(p_te / (1 - p_te))
    kal = sm.Logit(yte, sm.add_constant(lp)).fit(disp=0, cov_type="HAC", cov_kwds={"maxlags": lag_hac})
    citl = sm.GLM(yte, np.ones((len(yte), 1)), family=sm.families.Binomial(), offset=lp).fit(
        cov_type="HAC", cov_kwds={"maxlags": lag_hac})
    kemiringan, se_k = float(kal.params[1]), float(kal.bse[1])
    kalibrasi = {"intersep": float(kal.params[0]), "se_intersep": float(kal.bse[0]),
                 "kemiringan": kemiringan, "se_kemiringan": se_k, "z_kemiringan": (kemiringan - 1) / se_k,
                 "p_kemiringan": float(2 * (1 - __import__("scipy").stats.norm.cdf(abs((kemiringan - 1) / se_k)))),
                 "citl": float(citl.params[0]), "p_citl": float(citl.pvalues[0]),
                 "rata_p": float(p_te.mean()), "frekuensi": float(yte.mean())}

    return {"B": B, "blok": blok, "lag_hac": lag_hac, "auc": auc_boot,
            "koef": koef, "wald": wald, "n_sig_biasa": int(sum(r["p_biasa"] < 0.05 for r in koef)),
            "n_sig_hac": int(sum(r["p_hac"] < 0.05 for r in koef)), "kepekaan_lag": kepekaan,
            "rasio_se": float(np.median([r["se_hac"] / r["se_biasa"] for r in koef])),
            "n_vif10": int(sum(r["vif"] > 10 for r in koef)), "kalibrasi": kalibrasi}


def baca_stabilitas(results_dir, label) -> dict | None:
    """Ringkasan src/stabilitas.py (bila sudah dijalankan)."""
    f, fr = results_dir / "stabilitas_ringkas.csv", results_dir / "stabilitas_runs.csv"
    if not f.exists() or not fr.exists():
        return None
    ring = pd.read_csv(f)
    runs = pd.read_csv(fr, dtype={"solution": str})
    ring["label"] = [label(n) for n in ring["variabel"]]
    for kol, isi in (("frekuensi_60_run", 0.0), ("di_terbaik", False)):
        if kol not in ring:
            ring[kol] = isi
    return {"B": int(len(runs)), "n_vars_median": float(runs["n_vars"].median()),
            "n_vars_min": int(runs["n_vars"].min()), "n_vars_max": int(runs["n_vars"].max()),
            "variabel": json_aman(ring)}


def json_aman(df: pd.DataFrame) -> list[dict]:
    import json
    return json.loads(df.to_json(orient="records"))


def koreksi_holm(p: dict) -> dict:
    """Koreksi Holm-Bonferroni untuk beberapa uji sekaligus. p: {nama: p-value}. Hasil: {nama: p terkoreksi}.
    Urutkan p dari kecil ke besar; p ke-i (mulai 0) dikali (m - i), lalu dibuat tidak turun dan dibatasi 1."""
    item = sorted((v, k) for k, v in p.items() if v is not None and not np.isnan(v))
    m, hasil, batas = len(item), {}, 0.0
    for i, (v, k) in enumerate(item):
        batas = max(batas, min(1.0, (m - i) * v))
        hasil[k] = float(batas)
    return hasil
