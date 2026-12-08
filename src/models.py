"""
models.py
=========
Pembuat model klasifikasi: SVM, KNN, dan Soft Voting SVM-KNN.
Langkah flowchart: LATIH MODEL KANDIDAT -> TRAIN SVM / TRAIN KNN / SOFT VOTING SVM-KNN

Isi:
    0. Pengaman versi sklearn + pembungkam FutureWarning "probability" (jalan saat di-import)
    1. make_svm(...)       -> SVC dengan probabilitas
    2. make_knn(...)       -> KNN jarak Euclidean
    3. make_ensemble(...)  -> VotingClassifier soft (SVM + KNN)
    4. make_model(...)     -> model default per tipe skenario ("svm", "knn", "ens")
    5. Uji otomatis        -> jalankan: python -m src.models

File ini hanya membuat model. Grid hyperparameter dan tuning ada di src/tuning.py (langkah 7).
Nama sub-model ensemble dibuat tetap "svm" dan "knn", sehingga di dalam pipeline
nama parameternya konsisten: clf__svm__C, clf__knn__n_neighbors, clf__weights.
"""

import os
import warnings

import numpy as np
import sklearn
from packaging.version import Version
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from src import config


# =====================================================================
# 0. PENGAMAN VERSI & PEMBUNGKAM WARNING (dijalankan saat file ini di-import)
# =====================================================================
# scikit-learn 1.11 akan menghapus SVC(probability=True), padahal penelitian ini memakainya
# (Platt scaling, sesuai proposal). Karena itu versi dikunci di 1.9.x.
if Version(sklearn.__version__) >= Version("1.11"):
    raise RuntimeError(
        f"scikit-learn {sklearn.__version__} terdeteksi: versi scikit-learn harus 1.9.x, "
        "lihat requirements.txt (SVC(probability=True) dihapus di 1.11)."
    )

# Bungkam HANYA FutureWarning "The `probability` parameter was deprecated ...".
_PROBABILITY_WARNING = "The `probability` parameter was deprecated"
warnings.filterwarnings("ignore", message=_PROBABILITY_WARNING, category=FutureWarning)

# Proses paralel joblib (n_jobs=-1) adalah proses Python baru yang tidak mewarisi filter di atas,
# tetapi mewarisi environment variable. Format PYTHONWARNINGS: aksi:pesan:kategori.
# Harus diatur sebelum proses paralel pertama dibuat (cukup dengan meng-import file ini).
_ENV_FILTER = f"ignore:{_PROBABILITY_WARNING}:FutureWarning"
if _ENV_FILTER not in os.environ.get("PYTHONWARNINGS", ""):
    os.environ["PYTHONWARNINGS"] = ",".join(
        filter(None, [os.environ.get("PYTHONWARNINGS"), _ENV_FILTER]))


# =====================================================================
# 1. SVM
# =====================================================================
class CalibratedSVC(ClassifierMixin, BaseEstimator):
    """SVM dengan probabilitas dari CalibratedClassifierCV (versi 2).

    Langkah flowchart: TRAIN SVM (+ Platt scaling).

    Kenapa ada: di banyak fold, probabilitas SVC(probability=True) bawaan libsvm hampir konstan
    di 0,5 atau terbalik, padahal skor keputusannya baik (experiments_v2/KEPUTUSAN_PERBAIKAN.md).

    Cara kerja:
        - Platt scaling (sigmoid) dicocokkan pada skor keputusan out-of-fold dari
          StratifiedKFold(n_folds_kalibrasi, shuffle=True, random_state), lalu dipasang
          pada satu SVC yang dilatih di seluruh data latih (ensemble=False).
        - predict() memakai tanda skor keputusan SVC tersebut, sama seperti SVC biasa.
        - predict_proba() memakai sigmoid hasil kalibrasi.
    Nama parameter sama dengan SVC (C, gamma, kernel, class_weight), jadi grid tidak berubah.
    """

    def __init__(self, C=1.0, gamma="scale", kernel="rbf", class_weight=None,
                 n_folds_kalibrasi=5, random_state=None):
        self.C = C
        self.gamma = gamma
        self.kernel = kernel
        self.class_weight = class_weight
        self.n_folds_kalibrasi = n_folds_kalibrasi
        self.random_state = random_state

    def fit(self, X, y):
        svc = SVC(C=self.C, gamma=self.gamma, kernel=self.kernel, class_weight=self.class_weight,
                  random_state=self.random_state)
        cv = StratifiedKFold(n_splits=self.n_folds_kalibrasi, shuffle=True, random_state=self.random_state)
        self.kalibrator_ = CalibratedClassifierCV(svc, method="sigmoid", cv=cv, ensemble=False).fit(X, y)
        self.svc_ = self.kalibrator_.calibrated_classifiers_[0].estimator   # SVC di seluruh data latih
        self.classes_ = self.kalibrator_.classes_
        return self

    def decision_function(self, X):
        return self.svc_.decision_function(X)

    def predict(self, X):
        return self.svc_.predict(X)

    def predict_proba(self, X):
        return self.kalibrator_.predict_proba(X)


def make_svm(C=1.0, gamma="scale", kernel="rbf", class_weight=None, metode=None):
    """Buat model SVM.

    Langkah flowchart: TRAIN SVM.

    Masukan :
        C            -> kekuatan penalti kesalahan
        gamma        -> jangkauan pengaruh satu titik ("scale", "auto", atau angka)
        kernel       -> "rbf" atau "linear"
        class_weight -> None (biasa) atau "balanced" (dipakai skenario T01)
        metode       -> "kalibrasi" (v2) atau "libsvm" (v1); default config.SVM_PROBA
    Keluaran: model SVM yang bisa memberi probabilitas (wajib untuk soft voting).
              "kalibrasi" -> CalibratedSVC; "libsvm" -> SVC(probability=True).
    """
    metode = config.SVM_PROBA if metode is None else metode
    if metode == "kalibrasi":
        return CalibratedSVC(C=C, gamma=gamma, kernel=kernel, class_weight=class_weight,
                             n_folds_kalibrasi=config.N_FOLDS_KALIBRASI, random_state=config.RANDOM_STATE)
    if metode == "libsvm":
        return SVC(C=C, gamma=gamma, kernel=kernel, class_weight=class_weight,
                   probability=True, random_state=config.RANDOM_STATE)
    raise ValueError(f"metode {metode!r} tidak dikenal. Pilih 'kalibrasi' atau 'libsvm'.")


# =====================================================================
# 2. KNN
# =====================================================================
def make_knn(n_neighbors=5):
    """Buat model KNN dengan jarak Euclidean.

    Langkah flowchart: TRAIN KNN.

    Masukan : n_neighbors -> jumlah tetangga yang ikut voting
    Keluaran: KNeighborsClassifier (metric Minkowski dengan p=2 = jarak Euclidean).
    """
    return KNeighborsClassifier(n_neighbors=n_neighbors, metric="minkowski", p=2)


# =====================================================================
# 3. ENSEMBLE (SOFT VOTING SVM-KNN)
# =====================================================================
def make_ensemble(svm=None, knn=None, weights=(0.5, 0.5)):
    """Gabungkan SVM dan KNN dengan soft voting.

    Langkah flowchart: SOFT VOTING SVM-KNN.
    Probabilitas akhir = rata-rata berbobot dari probabilitas SVM dan KNN.

    Masukan :
        svm     -> model SVM (default make_svm())
        knn     -> model KNN (default make_knn())
        weights -> (w_svm, w_knn)
    Keluaran: VotingClassifier(voting="soft") dengan sub-model bernama "svm" dan "knn".
    """
    svm = make_svm() if svm is None else svm
    knn = make_knn() if knn is None else knn
    return VotingClassifier([("svm", svm), ("knn", knn)], voting="soft", weights=list(weights))


# =====================================================================
# 4. MODEL DEFAULT PER SKENARIO
# =====================================================================
def make_model(model_type, class_weight=None):
    """Buat model default sesuai kolom "model" di config.SCENARIOS.

    Langkah flowchart: LATIH MODEL KANDIDAT (dipakai pipeline tiap skenario).

    Masukan :
        model_type   -> "svm", "knn", atau "ens"
        class_weight -> hanya dipakai SVM (skenario T01); untuk ens diteruskan ke SVM di dalamnya
    Keluaran: model dengan parameter bawaan (nilai tepatnya dicari nanti di tuning).
    Error   : ValueError jika model_type tidak dikenal.
    """
    if model_type == "svm":
        return make_svm(class_weight=class_weight)
    if model_type == "knn":
        return make_knn()
    if model_type == "ens":
        return make_ensemble(svm=make_svm(class_weight=class_weight))
    raise ValueError(f"model_type {model_type!r} tidak dikenal. Pilih salah satu: 'svm', 'knn', 'ens'.")


# =====================================================================
# 5. UJI OTOMATIS (jalankan: python -m src.models)
# =====================================================================
def _run_tests():
    """Uji a-h untuk memastikan model benar.

    Masukan : tidak ada (memakai load_clean_data, build_pipeline, dan satu split outer seed 42).
    Keluaran: True jika semua uji LULUS. Hasil tiap uji dicetak ke layar.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    from src.data import load_clean_data
    from src.preprocessing import build_pipeline

    hasil = {}

    def cek(kode, nama, lulus, detail=""):
        hasil[kode] = bool(lulus)
        print(f"[{'LULUS' if lulus else 'GAGAL'}] {kode}. {nama}")
        if detail:
            print("        " + detail.replace("\n", "\n        "))

    X, y, groups, _ = load_clean_data()
    outer = StratifiedGroupKFold(n_splits=config.N_OUTER_FOLDS, shuffle=True,
                                 random_state=config.RANDOM_STATE)
    tr, te = next(outer.split(X, y, groups))
    X_tr, y_tr, X_te = X[tr], y[tr], X[te]
    print(f"Split outer pertama (seed {config.RANDOM_STATE}): train {len(tr)}, test {len(te)}\n")

    def pipa(model):
        """Pipeline lengkap scaler -> LOF -> SMOTE -> model, seperti di penelitian."""
        return build_pipeline(model, use_lof=True, use_smote=True)

    # a. SVM, KNN, Ensemble: fit & predict_proba
    ok_a, baris = True, []
    for tipe in ("svm", "knn", "ens"):
        p = pipa(make_model(tipe)).fit(X_tr, y_tr)
        proba = p.predict_proba(X_te)
        ok = proba.shape == (len(X_te), 2) and np.allclose(proba.sum(axis=1), 1.0)
        ok_a &= ok
        baris.append(f"{tipe}: proba {proba.shape}, jumlah tiap baris min/maks "
                     f"{proba.sum(axis=1).min():.6f}/{proba.sum(axis=1).max():.6f}")
    cek("a", "SVM, KNN, Ensemble fit & predict_proba, bentuk (n_test, 2), baris berjumlah 1",
        ok_a, "\n".join(baris))

    # b. Soft voting = rata-rata berbobot (0.7, 0.3), pakai sub-model yang sudah di-fit di dalam ensemble
    w_svm, w_knn = 0.7, 0.3
    p_ens = pipa(make_ensemble(weights=(w_svm, w_knn))).fit(X_tr, y_tr)
    X_te_s = p_ens.named_steps["scaler"].transform(X_te)       # data uji hanya di-scale
    ens = p_ens.named_steps["clf"]
    proba_svm = ens.named_estimators_["svm"].predict_proba(X_te_s)
    proba_knn = ens.named_estimators_["knn"].predict_proba(X_te_s)
    manual = (w_svm * proba_svm + w_knn * proba_knn) / (w_svm + w_knn)
    proba_ens = p_ens.predict_proba(X_te)
    selisih = np.abs(proba_ens - manual).max()
    cek("b", "Soft voting == (w_svm*proba_svm + w_knn*proba_knn) / (w_svm + w_knn)",
        np.allclose(proba_ens, manual), f"bobot ({w_svm}, {w_knn}), selisih maksimum {selisih:.2e}")

    # c. Prediksi ensemble == argmax proba
    pred = p_ens.predict(X_te)
    argmax = p_ens.classes_[np.argmax(proba_ens, axis=1)]
    cek("c", "Prediksi ensemble == argmax dari proba ensemble", np.array_equal(pred, argmax),
        f"{len(pred)} prediksi, cocok semua? {np.array_equal(pred, argmax)}")

    # d. Nama parameter di dalam pipeline
    perlu = {
        "ens": ["clf__svm__C", "clf__svm__gamma", "clf__svm__kernel", "clf__knn__n_neighbors", "clf__weights"],
        "svm": ["clf__C", "clf__gamma", "clf__kernel"],
        "knn": ["clf__n_neighbors"],
    }
    ok_d, baris = True, []
    for tipe, nama in perlu.items():
        params = pipa(make_model(tipe)).get_params()
        hilang = [n for n in nama if n not in params]
        ok_d &= not hilang
        baris.append(f"{tipe}: {'semua ada' if not hilang else 'HILANG ' + str(hilang)} -> {nama}")
    cek("d", "Nama parameter grid tersedia di pipeline", ok_d, "\n".join(baris))

    # e. SVM class_weight balanced (T01)
    svm_cw = make_svm(class_weight="balanced")
    p_cw = pipa(svm_cw).fit(X_tr, y_tr)
    proba_cw = p_cw.predict_proba(X_te)
    cek("e", "make_svm(class_weight='balanced') jalan (T01)",
        svm_cw.class_weight == "balanced" and proba_cw.shape == (len(X_te), 2),
        f"class_weight={svm_cw.class_weight}, proba {proba_cw.shape}")

    # f. Reproducible
    pr1 = pipa(make_svm()).fit(X_tr, y_tr).predict_proba(X_te)
    pr2 = pipa(make_svm()).fit(X_tr, y_tr).predict_proba(X_te)
    cek("f", "Reproducible: dua kali fit SVM -> predict_proba identik", np.array_equal(pr1, pr2),
        f"selisih maksimum {np.abs(pr1 - pr2).max():.2e}")

    # g. make_model dengan tipe tidak dikenal
    try:
        make_model("xyz")
        cek("g", "make_model('xyz') -> error yang jelas", False, "tidak ada error")
    except ValueError as e:
        cek("g", "make_model('xyz') -> error yang jelas", "xyz" in str(e) and "svm" in str(e), f"ValueError: {e}")

    # h. GridSearchCV paralel (n_jobs=-1) tidak memunculkan warning probability
    import subprocess
    import sys
    # Dijalankan di proses Python baru supaya stderr proses paralel (joblib) ikut tertangkap.
    # Proses baru hanya meng-import src.models, jadi yang diuji adalah pengaturan di file ini.
    kode = (
        "from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold\n"
        "from src import config\n"
        "from src.data import load_clean_data\n"
        "from src.models import make_svm\n"
        "from src.preprocessing import build_pipeline\n"
        "X, y, g, _ = load_clean_data()\n"
        "cv = StratifiedGroupKFold(n_splits=config.N_INNER_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)\n"
        "gs = GridSearchCV(build_pipeline(make_svm(), True, True), {'clf__C': [1, 10]}, cv=cv,\n"
        "                  scoring=config.SCORING, n_jobs=-1)\n"
        "gs.fit(X, y, groups=g)\n"
        "print('kandidat', len(gs.cv_results_['params']), 'terbaik', gs.best_params_)\n"
    )
    proses = subprocess.run([sys.executable, "-c", kode], capture_output=True, text=True,
                            cwd=config.ROOT_DIR,
                            env={k: v for k, v in os.environ.items() if k != "PYTHONWARNINGS"})
    # Filter harus spesifik: FutureWarning lain tetap muncul
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("default")
        warnings.filterwarnings("ignore", message=_PROBABILITY_WARNING, category=FutureWarning)
        warnings.warn("peringatan lain", FutureWarning)
        warnings.warn(_PROBABILITY_WARNING + " (contoh)", FutureWarning)
    lain_muncul = [str(x.message) for x in w] == ["peringatan lain"]
    ada_warning = "probability" in proses.stderr
    cek("h", "GridSearchCV paralel (n_jobs=-1) tanpa warning probability; warning lain tidak ikut dibungkam",
        proses.returncode == 0 and not ada_warning and lain_muncul,
        f"proses anak selesai (kode {proses.returncode}): {proses.stdout.strip()}\n"
        f"stderr proses paralel mengandung 'probability'? {ada_warning} "
        f"(panjang stderr {len(proses.stderr)})\n"
        f"warning lain tetap muncul? {lain_muncul}")

    n_lulus = sum(hasil.values())
    print(f"\nHasil: {n_lulus}/{len(hasil)} uji LULUS")
    return n_lulus == len(hasil)


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run_tests() else 1)
