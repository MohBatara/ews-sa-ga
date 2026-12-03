"""
model.py
Tahap 3: regresi logistik dan fungsi tujuan BIC.

Isi modul ini dipakai lagi oleh SA dan GA:
  - load_dataset()  : baca dataset, pisah latih/uji, standardisasi fitur
  - fit_logit()     : estimasi regresi logistik dengan metode Newton-Raphson (MLE)
  - BICObjective    : fungsi tujuan BIC(s) untuk vektor biner s -> yang diminimumkan SA & GA
  - auc(), choose_cutoff(), classify_metrics() : evaluasi model

Jika dijalankan langsung, modul ini membuat model pembanding (semua 32 variabel)
dan mengukur waktu satu kali evaluasi BIC:
    python src/model.py
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_DIR / "data" / "processed" / "dataset.csv"


# ======================================================================
# 1. Data
# ======================================================================
def load_dataset() -> dict:
    """Baca dataset, ambil kolom fitur, lalu standardisasi (z-score) memakai
    rata-rata & simpangan baku DATA LATIH saja (data uji tidak boleh 'mengintip')."""
    df = pd.read_csv(DATA_FILE, parse_dates=["date"], index_col="date")
    names = [c for c in df.columns if "_lag" in c]
    train = df[(df["split"] == "train") & df["target"].notna()]
    test = df[(df["split"] == "test") & df["target"].notna()]
    mean, std = train[names].mean(), train[names].std()

    def z(d: pd.DataFrame) -> np.ndarray:
        return ((d[names] - mean) / std).to_numpy()

    return {
        "names": names,
        "X_train": z(train), "y_train": train["target"].to_numpy(),
        "X_test": z(test), "y_test": test["target"].to_numpy(),
        "dates_test": test.index,
        "X_latest": z(df[df["target"].isna()]), "dates_latest": df.index[df["target"].isna()],
    }


# ======================================================================
# 2. Regresi logistik (MLE dengan Newton-Raphson)
# ======================================================================
def fit_logit(X: np.ndarray, y: np.ndarray, max_iter: int = 50, tol: float = 1e-8,
              ridge: float = 1e-6) -> tuple[np.ndarray, float]:
    """Estimasi beta yang memaksimumkan log-likelihood
        l(beta) = sum[ y*eta - log(1 + exp(eta)) ],  eta = b0 + X b
    dengan iterasi Newton-Raphson: beta <- beta + H^-1 * gradien.
    'ridge' sangat kecil hanya untuk menjaga kestabilan numerik bila ada kolinearitas.
    Mengembalikan (beta, log-likelihood). beta[0] adalah intersep."""
    n = X.shape[0]
    Z = np.column_stack([np.ones(n), X])           # tambah kolom 1 untuk intersep
    beta = np.zeros(Z.shape[1])
    for _ in range(max_iter):
        p = 1.0 / (1.0 + np.exp(-(Z @ beta)))      # peluang P(Y=1)
        grad = Z.T @ (y - p) - ridge * beta         # gradien log-likelihood
        H = (Z * (p * (1 - p))[:, None]).T @ Z      # matriks informasi (negatif Hessian)
        H[np.diag_indices_from(H)] += ridge
        step = np.linalg.solve(H, grad)
        beta += step
        if np.max(np.abs(step)) < tol:              # konvergen
            break
    eta = Z @ beta
    loglik = float(np.sum(y * eta - np.logaddexp(0.0, eta)))
    return beta, loglik


def predict_proba(beta: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Peluang tekanan dalam 10 hari ke depan untuk tiap baris X."""
    return 1.0 / (1.0 + np.exp(-(beta[0] + X @ beta[1:])))


# ======================================================================
# 3. Fungsi tujuan untuk SA dan GA
# ======================================================================
class BICObjective:
    """BIC(s) = -2 ln L + k ln n, dengan k = jumlah variabel terpilih + 1 (intersep).
    s adalah vektor biner sepanjang jumlah kandidat variabel: 1 = variabel masuk model.
    Makin kecil BIC makin baik. Hasil disimpan (cache) agar subset yang sama tidak
    diestimasi ulang, tetapi setiap pemanggilan tetap DIHITUNG sebagai satu evaluasi
    supaya perbandingan anggaran evaluasi SA vs GA tetap adil."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X, self.y = X, y
        self.n = len(y)
        self.cache: dict[tuple, float] = {}
        self.n_eval = 0

    def __call__(self, s) -> float:
        self.n_eval += 1
        key = tuple(int(v) for v in s)
        if key not in self.cache:
            idx = np.flatnonzero(key)
            _, loglik = fit_logit(self.X[:, idx], self.y)
            self.cache[key] = -2.0 * loglik + (len(idx) + 1) * np.log(self.n)
        return self.cache[key]


# ======================================================================
# 4. Evaluasi
# ======================================================================
def auc(y: np.ndarray, p: np.ndarray) -> float:
    """AUC = peluang skor kasus tekanan lebih tinggi daripada kasus normal
    (dihitung lewat statistik Mann-Whitney dengan peringkat)."""
    ranks = pd.Series(p).rank().to_numpy()
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def choose_cutoff(y: np.ndarray, p: np.ndarray, mu: float = 0.5) -> float:
    """Pilih ambang alarm c yang meminimumkan fungsi kerugian
        L(c) = mu * (proporsi tekanan terlewat) + (1 - mu) * (proporsi alarm palsu).
    Dihitung di DATA LATIH, lalu dipakai apa adanya di data uji."""
    best_c, best_loss = 0.5, np.inf
    for c in np.unique(np.quantile(p, np.linspace(0.01, 0.99, 197))):
        alarm = p >= c
        miss = np.mean(~alarm[y == 1])     # galat tipe I: tekanan tidak diberi alarm
        false = np.mean(alarm[y == 0])     # galat tipe II: alarm padahal tidak ada tekanan
        loss = mu * miss + (1 - mu) * false
        if loss < best_loss:
            best_c, best_loss = float(c), loss
    return best_c


def classify_metrics(y: np.ndarray, p: np.ndarray, c: float) -> dict:
    alarm = p >= c
    tp, fp = np.sum(alarm & (y == 1)), np.sum(alarm & (y == 0))
    return {"sensitivitas": tp / np.sum(y == 1),
            "spesifisitas": np.mean(~alarm[y == 0]),
            "presisi": tp / max(tp + fp, 1)}


# ======================================================================
# Model pembanding: logit dengan semua variabel
# ======================================================================
def main() -> None:
    d = load_dataset()
    k = len(d["names"])
    print(f"Data latih: {len(d['y_train'])} hari | data uji: {len(d['y_test'])} hari | kandidat variabel: {k}")

    obj = BICObjective(d["X_train"], d["y_train"])
    print(f"BIC model kosong (hanya intersep): {obj(np.zeros(k)):.2f}")
    t0 = time.perf_counter()
    bic_full = obj(np.ones(k))
    print(f"BIC model penuh ({k} variabel):   {bic_full:.2f}  ({(time.perf_counter() - t0) * 1000:.1f} ms)")

    # Uji kecepatan: 200 subset acak
    rng = np.random.default_rng(0)
    t0 = time.perf_counter()
    for _ in range(200):
        obj(rng.integers(0, 2, k))
    ms = (time.perf_counter() - t0) / 200 * 1000
    print(f"Rata-rata waktu satu evaluasi BIC: {ms:.1f} ms -> 10.000 evaluasi ~ {ms * 10:.0f} detik")

    # Evaluasi model penuh
    beta, _ = fit_logit(d["X_train"], d["y_train"])
    p_tr, p_te = predict_proba(beta, d["X_train"]), predict_proba(beta, d["X_test"])
    c = choose_cutoff(d["y_train"], p_tr)
    m = classify_metrics(d["y_test"], p_te, c)
    print("\nModel pembanding (semua variabel):")
    print(f"  AUC latih: {auc(d['y_train'], p_tr):.3f} | AUC uji: {auc(d['y_test'], p_te):.3f}")
    print(f"  Ambang alarm (dari data latih): {c:.3f}")
    print(f"  Di data uji -> sensitivitas {m['sensitivitas']:.1%} | spesifisitas {m['spesifisitas']:.1%} "
          f"| presisi {m['presisi']:.1%}")

    # Cek silang dengan statsmodels (pustaka standar) agar implementasi Newton-Raphson terbukti benar
    try:
        import statsmodels.api as sm
        ll_sm = sm.Logit(d["y_train"], sm.add_constant(d["X_train"])).fit(disp=0).llf
        print(f"\nCek silang log-likelihood: buatan sendiri {fit_logit(d['X_train'], d['y_train'])[1]:.4f} "
              f"| statsmodels {ll_sm:.4f}")
    except Exception as e:
        print(f"\n(Cek silang statsmodels dilewati: {e})")


if __name__ == "__main__":
    main()
