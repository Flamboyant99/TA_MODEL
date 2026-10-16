"""
preprocessing.py
================
Alat praproses yang HANYA mengenai data latih.
Langkah flowchart: FIT STANDARDSCALER -> LOF (buang outlier) -> SMOTE -> model

Isi:
    1. class_counts(y)          -> jumlah baris per kelas (dipakai untuk laporan)
    2. LOFOutlierRemover        -> LOF sebagai sampler (membuang outlier dari data latih)
    3. AdaptiveSMOTE            -> SMOTE dengan k_neighbors adaptif (menambah data sehat sintetis)
    4. build_pipeline(...)      -> Pipeline scaler -> lof -> smote -> clf
    5. resampling_summary(...)  -> ringkasan jumlah baris sebelum/sesudah LOF & SMOTE
    6. Uji otomatis             -> jalankan: python -m src.preprocessing

Kenapa data uji aman: imblearn.pipeline.Pipeline hanya memanggil fit_resample
(LOF dan SMOTE) saat fit. Saat predict / predict_proba, step sampler dilewati,
sehingga data uji hanya di-transform oleh scaler.
"""

import warnings

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from src import config


# =====================================================================
# 1. HITUNG BARIS PER KELAS
# =====================================================================
def class_counts(y):
    """Hitung jumlah baris tiap kelas.

    Langkah flowchart: pendukung laporan (tidak mengubah data).

    Masukan : y -> label (array / list), 0 = sehat, 1 = Parkinson.
    Keluaran: dict {kelas: jumlah}, selalu memuat kelas 0 dan 1,
              contoh {0: 30, 1: 120}.
    """
    labels, counts = np.unique(np.asarray(y), return_counts=True)
    hasil = {0: 0, 1: 0}
    hasil.update({int(k): int(n) for k, n in zip(labels, counts)})
    return hasil


# =====================================================================
# 2. LOF SEBAGAI SAMPLER (PENGHAPUS OUTLIER)
# =====================================================================
class LOFOutlierRemover(BaseEstimator):
    """Membuang outlier dari data latih memakai Local Outlier Factor.

    Langkah flowchart: LOF (penghapusan noise).

    Parameter (di-tuning lewat GridSearchCV sebagai lof__n_neighbors, lof__contamination):
        n_neighbors   -> jumlah tetangga untuk menilai kepadatan (default 20)
        contamination -> perkiraan proporsi outlier yang dibuang (default 0.05)

    Hanya punya fit_resample (tidak punya transform), jadi Pipeline
    menjalankannya saat fit saja, tidak pernah saat predict.

    Info yang disimpan setelah fit_resample (untuk laporan):
        counts_before_     -> {kelas: jumlah} sebelum LOF
        counts_after_      -> {kelas: jumlah} sesudah LOF
        n_removed_         -> total baris yang dibuang
        n_neighbors_used_  -> n_neighbors yang benar-benar dipakai
    """

    def __init__(self, n_neighbors=20, contamination=0.05):
        self.n_neighbors = n_neighbors
        self.contamination = contamination

    def fit_resample(self, X, y):
        """Deteksi outlier lalu buang barisnya.

        Masukan : X (n_sampel x n_fitur, sudah di-scale), y (n_sampel,)
        Keluaran: X_bersih, y_bersih (baris berlabel -1 oleh LOF dibuang)
        """
        X, y = np.asarray(X), np.asarray(y)

        # Pengaman: n_neighbors tidak boleh >= jumlah sampel
        self.n_neighbors_used_ = min(self.n_neighbors, len(X) - 1)
        lof = LocalOutlierFactor(n_neighbors=self.n_neighbors_used_,
                                 contamination=self.contamination)
        label = lof.fit_predict(X)          # 1 = normal, -1 = outlier
        keep = label == 1

        self.counts_before_ = class_counts(y)
        self.counts_after_ = class_counts(y[keep])
        self.n_removed_ = int((~keep).sum())
        return X[keep], y[keep]


# =====================================================================
# 3. SMOTE ADAPTIF (PENYEIMBANG KELAS)
# =====================================================================
class AdaptiveSMOTE(BaseEstimator):
    """SMOTE dengan k_neighbors yang otomatis dikecilkan bila data minoritas sedikit.

    Langkah flowchart: SMOTE (penyeimbangan kelas).

    Parameter TIDAK di-tuning, default diambil dari config.SMOTE_PARAMS:
        k_neighbors=5, sampling_strategy=1.0 (1:1), random_state=42.
    k yang dipakai = min(k_neighbors, n_minoritas - 1), hanya sebagai pengaman.

    Info yang disimpan setelah fit_resample (untuk laporan):
        counts_before_ -> {kelas: jumlah} sebelum SMOTE
        counts_after_  -> {kelas: jumlah} sesudah SMOTE
        k_used_        -> k_neighbors yang benar-benar dipakai (None jika SMOTE dilewati)
        n_synthetic_   -> jumlah baris sintetis yang ditambahkan
    """

    def __init__(self, k_neighbors=config.SMOTE_PARAMS["k_neighbors"],
                 sampling_strategy=config.SMOTE_PARAMS["sampling_strategy"],
                 random_state=config.SMOTE_PARAMS["random_state"]):
        self.k_neighbors = k_neighbors
        self.sampling_strategy = sampling_strategy
        self.random_state = random_state

    def fit_resample(self, X, y):
        """Tambah data sintetis untuk kelas minoritas sampai seimbang.

        Masukan : X (n_sampel x n_fitur), y (n_sampel,)
        Keluaran: X_baru, y_baru (data asli + data sintetis kelas minoritas)
        """
        X, y = np.asarray(X), np.asarray(y)
        self.counts_before_ = class_counts(y)
        n_minoritas = min(self.counts_before_.values())

        # Pengaman: SMOTE butuh minimal 2 baris minoritas (1 baris + 1 tetangga)
        if n_minoritas < 2:
            warnings.warn(f"SMOTE dilewati: kelas minoritas hanya {n_minoritas} baris "
                          f"{self.counts_before_}.")
            self.k_used_ = None
            self.counts_after_ = dict(self.counts_before_)
            self.n_synthetic_ = 0
            return X, y

        self.k_used_ = min(self.k_neighbors, n_minoritas - 1)
        smote = SMOTE(k_neighbors=self.k_used_,
                      sampling_strategy=self.sampling_strategy,
                      random_state=self.random_state)
        X_res, y_res = smote.fit_resample(X, y)

        self.counts_after_ = class_counts(y_res)
        self.n_synthetic_ = len(y_res) - len(y)
        return X_res, y_res


# =====================================================================
# 4. MEMBANGUN PIPELINE
# =====================================================================
def build_pipeline(estimator, use_lof, use_smote, lof_params=None):
    """Susun pipeline scaler -> lof -> smote -> clf.

    Langkah flowchart: FIT STANDARDSCALER -> LOF -> SMOTE -> MODEL (per fold).

    Masukan :
        estimator  -> model sklearn (SVM, KNN, atau VotingClassifier)
        use_lof    -> True = pakai LOF, False = step "lof" diisi "passthrough"
        use_smote  -> True = pakai SMOTE, False = step "smote" diisi "passthrough"
        lof_params -> dict opsional, mis. {"n_neighbors": 10, "contamination": 0.03}
    Keluaran: imblearn.pipeline.Pipeline dengan nama step TETAP
              "scaler", "lof", "smote", "clf" (agar nama grid seperti
              lof__n_neighbors dan clf__C sama di semua skenario).
    """
    lof_step = LOFOutlierRemover(**(lof_params or {})) if use_lof else "passthrough"
    smote_step = AdaptiveSMOTE() if use_smote else "passthrough"
    return Pipeline([
        ("scaler", StandardScaler()),
        ("lof", lof_step),
        ("smote", smote_step),
        ("clf", estimator),
    ])


# =====================================================================
# 5. RINGKASAN JUMLAH DATA SEBELUM / SESUDAH RESAMPLING
# =====================================================================
def resampling_summary(pipeline, y_train=None):
    """Ambil info jumlah baris dari step lof dan smote yang sudah di-fit.

    Langkah flowchart: pendukung laporan per fold (jumlah data sebelum/sesudah LOF & SMOTE).

    Masukan :
        pipeline -> Pipeline hasil build_pipeline yang SUDAH di-fit
        y_train  -> label data latih (opsional). Dipakai untuk jumlah awal
                    bila LOF dan SMOTE sama-sama "passthrough".
    Keluaran: dict datar, contoh
        {"train_sehat": 30, "train_pd": 120,
         "lof_dibuang": 8, "lof_sehat": 29, "lof_pd": 113,
         "smote_k": 5, "smote_sintetis": 84, "akhir_sehat": 113, "akhir_pd": 113}
        Step yang dilewati -> jumlah sama dengan step sebelumnya, lof_dibuang = 0, smote_k = None.
    """
    lof = pipeline.named_steps["lof"]
    smote = pipeline.named_steps["smote"]
    pakai_lof = lof != "passthrough"
    pakai_smote = smote != "passthrough"

    # Jumlah awal: dari LOF, lalu SMOTE, lalu y_train (urutan sumber yang tersedia)
    if pakai_lof:
        awal = lof.counts_before_
    elif pakai_smote:
        awal = smote.counts_before_
    elif y_train is not None:
        awal = class_counts(y_train)
    else:
        awal = {0: None, 1: None}

    setelah_lof = lof.counts_after_ if pakai_lof else awal
    akhir = smote.counts_after_ if pakai_smote else setelah_lof

    return {
        "train_sehat": awal[0], "train_pd": awal[1],
        "lof_dibuang": lof.n_removed_ if pakai_lof else 0,
        "lof_sehat": setelah_lof[0], "lof_pd": setelah_lof[1],
        "smote_k": smote.k_used_ if pakai_smote else None,
        "smote_sintetis": smote.n_synthetic_ if pakai_smote else 0,
        "akhir_sehat": akhir[0], "akhir_pd": akhir[1],
    }


# =====================================================================
# 6. UJI OTOMATIS (jalankan: python -m src.preprocessing)
# =====================================================================
def _run_tests():
    """Uji a-i: memastikan LOF/SMOTE hanya mengenai data latih.

    Masukan : tidak ada (memakai load_clean_data dan satu split outer seed 42).
    Keluaran: True jika semua uji LULUS. Hasil tiap uji dicetak ke layar.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

    from src.data import load_clean_data

    hasil = {}

    def cek(kode, nama, lulus, detail=""):
        hasil[kode] = bool(lulus)
        print(f"[{'LULUS' if lulus else 'GAGAL'}] {kode}. {nama}")
        if detail:
            print("        " + detail.replace("\n", "\n        "))

    def model():
        return LogisticRegression(max_iter=1000)   # model sederhana, hanya untuk tes

    # --- Satu split outer (seed 42) ---
    X, y, groups, _ = load_clean_data()
    outer = StratifiedGroupKFold(n_splits=config.N_OUTER_FOLDS, shuffle=True,
                                 random_state=config.RANDOM_STATE)
    tr, te = next(outer.split(X, y, groups))
    X_tr, y_tr, g_tr = X[tr], y[tr], groups[tr]
    X_te, y_te = X[te], y[te]
    print(f"Split outer pertama (seed {config.RANDOM_STATE}): train {len(tr)} baris "
          f"{class_counts(y_tr)}, test {len(te)} baris {class_counts(y_te)}\n")

    # a. Tidak ada subjek bocor
    irisan = set(g_tr) & set(groups[te])
    cek("a", "Tidak ada subjek yang sama di train dan test", len(irisan) == 0,
        f"subjek train {len(set(g_tr))}, subjek test {len(set(groups[te]))}, irisan {sorted(irisan)}")

    # Pipeline lengkap: scaler -> LOF -> SMOTE -> model
    lof_params = {"n_neighbors": 20, "contamination": 0.05}
    pipe = build_pipeline(model(), use_lof=True, use_smote=True, lof_params=lof_params)
    pipe.fit(X_tr, y_tr)
    scaler = pipe.named_steps["scaler"]
    lof = pipe.named_steps["lof"]
    smote = pipe.named_steps["smote"]

    # b. Scaler di-fit hanya di data latih
    sama_train = np.allclose(scaler.mean_, X_tr.mean(axis=0))
    sama_semua = np.allclose(scaler.mean_, X.mean(axis=0))
    cek("b", "Scaler di-fit hanya di data latih", sama_train and not sama_semua,
        f"mean_ == mean(X_train)? {sama_train} | mean_ == mean(X_train+X_test)? {sama_semua}")

    # c. LOF hanya mengurangi data latih, sekitar contamination x n_train
    target = lof_params["contamination"] * len(X_tr)
    dibuang = {k: lof.counts_before_[k] - lof.counts_after_[k] for k in (0, 1)}
    ok_c = (abs(lof.n_removed_ - target) <= 1
            and sum(lof.counts_after_.values()) == len(X_tr) - lof.n_removed_)
    cek("c", "LOF hanya mengurangi data latih (~ contamination x n_train)", ok_c,
        f"n_train {len(X_tr)} x {lof_params['contamination']} = {target:.2f} -> dibuang {lof.n_removed_}\n"
        f"sebelum {lof.counts_before_} -> sesudah {lof.counts_after_}\n"
        f"terbuang per kelas: sehat {dibuang[0]}, Parkinson {dibuang[1]}")

    # d. SMOTE menyeimbangkan dan hanya menambah kelas sehat
    sb, sa = smote.counts_before_, smote.counts_after_
    ok_d = sa[0] == sa[1] and sa[1] == sb[1] and sa[0] > sb[0] and smote.n_synthetic_ == sa[0] - sb[0]
    cek("d", "SMOTE: sehat == Parkinson, sintetis hanya di kelas sehat", ok_d,
        f"sebelum {sb} -> sesudah {sa}, sintetis {smote.n_synthetic_}, k dipakai {smote.k_used_}")

    # e. Data uji tidak kena LOF/SMOTE (hanya scaler)
    pred = pipe.predict(X_te)
    proba = pipe.predict_proba(X_te)
    proba_manual = pipe.named_steps["clf"].predict_proba(scaler.transform(X_te))
    ok_e = len(pred) == len(X_te) and proba.shape == (len(X_te), 2) and np.allclose(proba, proba_manual)
    cek("e", "Data uji TIDAK kena LOF/SMOTE", ok_e,
        f"len(X_test) {len(X_te)}, prediksi {len(pred)}, predict_proba {proba.shape}\n"
        f"proba pipeline == clf(scaler(X_test))? {np.allclose(proba, proba_manual)}")

    # f. Empat kombinasi use_lof / use_smote
    ok_f, baris = True, []
    for use_lof in (False, True):
        for use_smote in (False, True):
            p = build_pipeline(model(), use_lof, use_smote).fit(X_tr, y_tr)
            n_pred = len(p.predict(X_te))
            ok_f &= n_pred == len(X_te)
            s = resampling_summary(p, y_tr)
            baris.append(f"LOF={use_lof!s:5} SMOTE={use_smote!s:5} -> pred {n_pred} | "
                         f"train {s['train_sehat']}:{s['train_pd']} -> akhir {s['akhir_sehat']}:{s['akhir_pd']} "
                         f"(dibuang LOF {s['lof_dibuang']}, sintetis {s['smote_sintetis']})")
    cek("f", "Empat kombinasi use_lof/use_smote bisa fit & predict", ok_f, "\n".join(baris))

    # g. GridSearchCV kecil dengan nama parameter lof__*
    inner = StratifiedGroupKFold(n_splits=config.N_INNER_FOLDS, shuffle=True,
                                 random_state=config.RANDOM_STATE)
    grid = {"lof__n_neighbors": [5, 10], "lof__contamination": [0.01, 0.05]}
    gs = GridSearchCV(build_pipeline(model(), True, True), grid, cv=inner,
                      scoring=config.SCORING, n_jobs=config.N_JOBS)
    try:
        gs.fit(X_tr, y_tr, groups=g_tr)
        ok_g = len(gs.cv_results_["params"]) == 4 and np.isfinite(gs.cv_results_["mean_test_score"]).all()
        detail = (f"kandidat {len(gs.cv_results_['params'])}, terbaik {gs.best_params_}, "
                  f"{config.SCORING} {gs.best_score_:.4f}")
    except Exception as e:  # noqa: BLE001 - uji harus melaporkan error apa pun
        ok_g, detail = False, f"error: {e!r}"
    cek("g", "GridSearchCV (lof__n_neighbors x lof__contamination) berjalan", ok_g, detail)

    # h. Reproducible
    p1 = build_pipeline(model(), True, True).fit(X_tr, y_tr)
    p2 = build_pipeline(model(), True, True).fit(X_tr, y_tr)
    ok_h = (np.array_equal(p1.predict(X_te), p2.predict(X_te))
            and np.array_equal(p1.predict_proba(X_te), p2.predict_proba(X_te)))
    cek("h", "Reproducible: dua kali fit -> prediksi identik", ok_h)

    # i. SMOTE adaptif pada data buatan (minoritas 4 baris -> k = 3)
    rng = np.random.default_rng(config.RANDOM_STATE)
    X_kecil = rng.normal(size=(24, 3))
    y_kecil = np.array([1] * 20 + [0] * 4)
    sm = AdaptiveSMOTE()
    with warnings.catch_warnings():
        warnings.simplefilter("error")          # warning dianggap gagal di kasus ini
        _, y_res = sm.fit_resample(X_kecil, y_kecil)
    # Kasus ekstrem: minoritas 1 baris -> dilewati dengan warning, data tidak berubah
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        X_1, y_1 = AdaptiveSMOTE().fit_resample(X_kecil[:21], y_kecil[:20].tolist() + [0])
    ok_i = sm.k_used_ == 3 and class_counts(y_res) == {0: 20, 1: 20} and len(w) == 1 and len(y_1) == 21
    cek("i", "SMOTE adaptif: minoritas 4 baris -> k = 3, tidak error", ok_i,
        f"minoritas 4: k dipakai {sm.k_used_}, {sm.counts_before_} -> {sm.counts_after_}\n"
        f"minoritas 1: warning {len(w)}x ({w[0].message if w else '-'}), baris tetap {len(y_1)}")

    n_lulus = sum(hasil.values())
    print(f"\nHasil: {n_lulus}/{len(hasil)} uji LULUS")
    return n_lulus == len(hasil)


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run_tests() else 1)
