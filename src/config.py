"""
config.py
=========
Semua pengaturan penelitian disimpan di satu tempat.
Langkah flowchart: START

File ini tidak menjalankan eksperimen. File lain (data.py, pipeline.py,
notebook) mengambil angka dari sini, sehingga semua skenario dijamin
memakai path, seed, fold, dan grid yang sama persis.

Cek isi file ini dari terminal (di folder TA_MODEL):
    python -m src.config
"""

from pathlib import Path


# =====================================================================
# 1. LOKASI FILE
# =====================================================================
# ROOT_DIR = folder TA_MODEL (file ini ada di TA_MODEL/src/config.py -> naik 1 tingkat dari src)
ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT_DIR / "data" / "raw" / "Data_set_justin.csv"            # data asli, JANGAN diubah
DATA_CLEAN = ROOT_DIR / "data" / "processed" / "parkinsons_clean.csv"   # data + kolom subject
RESULTS_DIR = ROOT_DIR / "results"                                      # hasil gabungan untuk Bab 4
EXPERIMENTS_DIR = ROOT_DIR / "experiments"                              # folder S01..S12 dan T01
EXPERIMENTS_V2_DIR = ROOT_DIR / "experiments_v2"                       # hasil v2 (probabilitas SVM dikalibrasi)
RESULTS_V2_DIR = ROOT_DIR / "results_v2"                                # hasil gabungan v2


# =====================================================================
# 2. NAMA KOLOM
# =====================================================================
NAME_COL = "name"          # contoh isi: phon_R01_S01_1 (bukan fitur, hanya sumber kode subjek)
TARGET_COL = "status"      # label: 1 = Parkinson (kelas positif), 0 = sehat
SUBJECT_COL = "subject"    # kolom baru hasil ekstraksi, contoh: S01

# Regex pengambil kode subjek dari kolom name:  phon_R01_S01_1 -> S01
SUBJECT_PATTERN = r"_(S\d+)_"


# =====================================================================
# 3. NILAI YANG HARUS MUNCUL SAAT CEK DATA ("kunci jawaban")
# =====================================================================
# Dipakai oleh assert di notebook 01_data_cleaning / data.py.
EXPECTED = {
    "n_rows": 195,               # jumlah rekaman suara
    "n_features": 22,            # fitur akustik (tanpa name, status, subject)
    "n_pd_rows": 147,            # rekaman Parkinson
    "n_healthy_rows": 48,        # rekaman sehat
    "n_subjects": 32,            # jumlah orang (UCI menyebut 31, data memuat 32 kode unik)
    "n_pd_subjects": 24,         # orang Parkinson
    "n_healthy_subjects": 8,     # orang sehat
}


# =====================================================================
# 4. SKEMA VALIDASI (Repeated Nested Stratified Group CV)
# =====================================================================
RANDOM_STATE = 42                                             # seed utama (model, SMOTE)
N_REPEATS = 10                                                # seluruh CV diulang 10 kali
REPEAT_SEEDS = [RANDOM_STATE + i for i in range(N_REPEATS)]   # 42, 43, ..., 51 (satu seed per ulangan)
N_OUTER_FOLDS = 5                                             # outer loop: mengukur performa akhir
N_INNER_FOLDS = 3                                             # inner loop: memilih hyperparameter
SCORING = "balanced_accuracy"                                 # kriteria pilih hyperparameter (bukan accuracy)

# Metode probabilitas SVM (lihat experiments_v2/KEPUTUSAN_PERBAIKAN.md)
#   "kalibrasi" -> v2: CalibratedClassifierCV(sigmoid, StratifiedKFold 5, ensemble=False)
#   "libsvm"    -> v1: SVC(probability=True), dipakai untuk mereproduksi hasil lama
SVM_PROBA = "kalibrasi"
N_FOLDS_KALIBRASI = 5
N_JOBS = -1                                                   # pakai semua core CPU


# =====================================================================
# 5. GRID HYPERPARAMETER (dicari di inner loop)
# =====================================================================
# LOF (penghapus noise/outlier): 5 x 4 = 20 kombinasi
LOF_GRID = {
    "n_neighbors": [5, 10, 15, 20, 30],          # jumlah tetangga untuk menilai kepadatan
    "contamination": [0.01, 0.03, 0.05, 0.10],   # perkiraan proporsi outlier yang dibuang
}

# SVM: 4 x 4 x 2 = 32 kombinasi
SVM_GRID = {
    "C": [0.1, 1, 10, 100],                  # kekuatan penalti kesalahan
    "gamma": ["scale", "auto", 0.001, 0.01], # jangkauan pengaruh satu titik (kernel rbf)
    "kernel": ["rbf", "linear"],             # bentuk batas keputusan
}

# KNN: 5 kombinasi (jarak Euclidean)
KNN_GRID = {
    "n_neighbors": [3, 5, 7, 9, 11],         # jumlah tetangga yang ikut voting
}

# Bobot soft voting (w_svm, w_knn): 9 kombinasi, (0.1, 0.9) ... (0.9, 0.1)
VOTING_WEIGHTS = [(round(0.1 * i, 1), round(1 - 0.1 * i, 1)) for i in range(1, 10)]


# =====================================================================
# 6. PARAMETER SMOTE (TETAP, tidak di-tuning)
# =====================================================================
# k_neighbors akan dibuat adaptif min(5, n_minoritas - 1) di preprocessing.py,
# hanya sebagai pengaman jika data sehat di suatu fold terlalu sedikit.
SMOTE_PARAMS = {
    "k_neighbors": 5,               # tetangga untuk membuat data sintetis (bawaan imblearn)
    "sampling_strategy": 1.0,       # 1:1 -> kelas sehat ditambah sampai sama dengan Parkinson
    "random_state": RANDOM_STATE,   # 42, agar data sintetis selalu sama
}


# =====================================================================
# 7. DAFTAR SKENARIO DAN PERBANDINGAN
# =====================================================================
# Kunci = nama folder di experiments/. model: "svm", "knn", atau "ens" (Voting SVM-KNN)
SCENARIOS = {
    "S01_SVM":                 {"use_lof": False, "use_smote": False, "model": "svm"},
    "S02_KNN":                 {"use_lof": False, "use_smote": False, "model": "knn"},
    "S03_LOF_SVM":             {"use_lof": True,  "use_smote": False, "model": "svm"},
    "S04_LOF_KNN":             {"use_lof": True,  "use_smote": False, "model": "knn"},
    "S05_LOF_SMOTE_SVM":       {"use_lof": True,  "use_smote": True,  "model": "svm"},
    "S06_LOF_SMOTE_KNN":       {"use_lof": True,  "use_smote": True,  "model": "knn"},
    "S07_LOF_SMOTE_Ensemble":  {"use_lof": True,  "use_smote": True,  "model": "ens"},   # model usulan
    "S08_Ensemble":            {"use_lof": False, "use_smote": False, "model": "ens"},
    "S09_LOF_Ensemble":        {"use_lof": True,  "use_smote": False, "model": "ens"},
    "S10_SMOTE_SVM":           {"use_lof": False, "use_smote": True,  "model": "svm"},
    "S11_SMOTE_KNN":           {"use_lof": False, "use_smote": True,  "model": "knn"},
    "S12_SMOTE_Ensemble":      {"use_lof": False, "use_smote": True,  "model": "ens"},
    # Tambahan: pembanding S05, menyeimbangkan kelas lewat bobot (tanpa data sintetis)
    "T01_LOF_SVM_ClassWeight": {"use_lof": True,  "use_smote": False, "model": "svm",
                                "class_weight": "balanced"},
    # Arahan dosen 2026-10-20: urutan dibalik SMOTE -> LOF, agar seluruh kombinasi lengkap.
    # Kunci "urutan": "lof_smote" (bawaan bila kunci tidak ada) atau "smote_lof".
    "S13_SMOTE_LOF_SVM":       {"use_lof": True,  "use_smote": True,  "model": "svm", "urutan": "smote_lof"},
    "S14_SMOTE_LOF_KNN":       {"use_lof": True,  "use_smote": True,  "model": "knn", "urutan": "smote_lof"},
    "S15_SMOTE_LOF_Ensemble":  {"use_lof": True,  "use_smote": True,  "model": "ens", "urutan": "smote_lof"},
}
DEFAULT_URUTAN = "lof_smote"   # urutan bila skenario tidak menuliskan kunci "urutan"

# 6 perbandingan utama untuk uji statistik + koreksi Holm (notebook 03): (A, B, keterangan)
MAIN_COMPARISONS = [
    ("S08_Ensemble",       "S09_LOF_Ensemble",       "Pengaruh LOF (tanpa SMOTE)"),
    ("S12_SMOTE_Ensemble", "S07_LOF_SMOTE_Ensemble", "Pengaruh LOF (dengan SMOTE)"),
    ("S08_Ensemble",       "S12_SMOTE_Ensemble",     "Pengaruh SMOTE (tanpa LOF)"),
    ("S09_LOF_Ensemble",   "S07_LOF_SMOTE_Ensemble", "Pengaruh SMOTE (dengan LOF)"),
    ("S05_LOF_SMOTE_SVM",  "S07_LOF_SMOTE_Ensemble", "Ensemble vs SVM tunggal"),
    ("S06_LOF_SMOTE_KNN",  "S07_LOF_SMOTE_Ensemble", "Ensemble vs KNN tunggal"),
]
# Perbandingan tambahan (di luar koreksi Holm): SMOTE vs class_weight
EXTRA_COMPARISONS = [
    ("S05_LOF_SMOTE_SVM",  "T01_LOF_SVM_ClassWeight", "SMOTE vs class_weight (SVM + LOF)"),
]
# Perbandingan urutan (arahan dosen 2026-10-20): keluarga uji TERPISAH, koreksi Holm sendiri (3 perbandingan)
ORDER_COMPARISONS = [
    ("S05_LOF_SMOTE_SVM",      "S13_SMOTE_LOF_SVM",      "Urutan LOF->SMOTE vs SMOTE->LOF (SVM)"),
    ("S06_LOF_SMOTE_KNN",      "S14_SMOTE_LOF_KNN",      "Urutan LOF->SMOTE vs SMOTE->LOF (KNN)"),
    ("S07_LOF_SMOTE_Ensemble", "S15_SMOTE_LOF_Ensemble", "Urutan LOF->SMOTE vs SMOTE->LOF (Ensemble)"),
]
ALPHA = 0.05   # batas signifikansi setelah koreksi Holm


# =====================================================================
# 8. CEK CEPAT (jalankan: python -m src.config)
# =====================================================================
if __name__ == "__main__":
    def n_comb(grid):
        """Jumlah kombinasi grid = hasil kali banyaknya nilai tiap parameter."""
        total = 1
        for values in grid.values():
            total *= len(values)
        return total

    n_lof, n_svm, n_knn, n_w = n_comb(LOF_GRID), n_comb(SVM_GRID), n_comb(KNN_GRID), len(VOTING_WEIGHTS)
    tahap_a, tahap_b, tahap_c = n_lof * n_svm, n_lof * n_knn, n_lof * n_w

    print("ROOT_DIR       :", ROOT_DIR)
    print("Data mentah    :", DATA_RAW.relative_to(ROOT_DIR), "| ada?", DATA_RAW.exists())
    print("Data bersih    :", DATA_CLEAN.relative_to(ROOT_DIR), "| ada?", DATA_CLEAN.exists())
    print("Seeds repeat   :", REPEAT_SEEDS)
    print(f"Fold           : outer={N_OUTER_FOLDS}, inner={N_INNER_FOLDS}, "
          f"hasil per skenario={N_REPEATS * N_OUTER_FOLDS}")
    print(f"Grid           : LOF={n_lof}, SVM={n_svm}, KNN={n_knn}, bobot={n_w}")
    print("Bobot voting   :", VOTING_WEIGHTS)
    print(f"Tuning bertahap: A={tahap_a}, B={tahap_b}, C={tahap_c}, "
          f"total={tahap_a + tahap_b + tahap_c} (vs semua kombinasi {n_lof * n_svm * n_knn * n_w})")
    print("Jumlah skenario:", len(SCENARIOS))
    print("Urutan         :", {k: v.get("urutan", DEFAULT_URUTAN) for k, v in SCENARIOS.items()
                               if v["use_lof"] and v["use_smote"]})
    print(f"Perbandingan   : utama={len(MAIN_COMPARISONS)}, tambahan={len(EXTRA_COMPARISONS)}, "
          f"urutan={len(ORDER_COMPARISONS)}")
