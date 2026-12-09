"""Running ulang skenario berbasis SVM dengan probabilitas SVM dikalibrasi (v2).

Hasil disimpan di experiments_v2/<skenario>/results. Folder experiments/ (v1) tidak disentuh.
Aman dihentikan: kalau dijalankan lagi, fold yang sudah selesai dilewati (resume=True).
"""
import time
import warnings

from src import config
from src.pipeline import run_scenario

warnings.filterwarnings("ignore")
SKENARIO = ["S07_LOF_SMOTE_Ensemble", "S05_LOF_SMOTE_SVM", "S08_Ensemble", "S09_LOF_Ensemble",
            "S12_SMOTE_Ensemble", "S15_SMOTE_LOF_Ensemble", "S01_SVM", "S03_LOF_SVM",
            "S10_SMOTE_SVM", "S13_SMOTE_LOF_SVM", "T01_LOF_SVM_ClassWeight"]

if __name__ == "__main__":
    assert config.SVM_PROBA == "kalibrasi", "config.SVM_PROBA harus 'kalibrasi'"
    for s in SKENARIO:
        t0 = time.time()
        run_scenario(s, results_dir=config.EXPERIMENTS_V2_DIR / s / "results", resume=True, verbose=False)
        print(f"SELESAI {s} dalam {(time.time() - t0) / 60:.1f} menit", flush=True)
    print("SEMUA SELESAI", flush=True)
