# CLAUDE.md — Konteks Proyek Tugas Akhir (baca dulu sebelum menulis kode)

## Identitas
- **Judul:** Peningkatan Performa Model Voting Ensemble SVM-KNN untuk Prediksi Penyakit Parkinson Berbasis Penghapusan Noise dan Penyeimbangan Kelas
- **Mahasiswa:** Adrian Jastin Prayoga (Jaypee), NIM 103052330027, S1 Sains Data, Telkom University
- **Pembimbing:** Dr. Nur Ghaniaviyanto Ramadhan (P1), Dr. Fhira Nhita (P2)
- Proposal sudah final. **Jangan mengubah keputusan metode di bawah tanpa bertanya dulu ke Jaypee.**

## Cara berkomunikasi
- Bahasa Indonesia, sederhana, ringkas. Jaypee sering minta "jelaskan sesederhana mungkin".
- Jelaskan setiap kode yang ditulis (apa fungsinya, kenapa perlu), karena Jaypee harus bisa menjelaskannya saat sidang.
- Kerjakan bertahap, ikuti urutan flowchart. Satu tahap selesai dan dicek dulu, baru lanjut.
- Lingkungan: Windows, VS Code, PowerShell, `.venv` (Python 3.12), folder di OneDrive.

## Data (UCI Parkinsons)
- 195 rekaman, 22 fitur akustik, kolom `name` (contoh `phon_R01_S01_1`) dan `status` (1 = Parkinson, 0 = sehat).
- 147 Parkinson : 48 sehat (3,06:1). Kelas positif = Parkinson (1).
- **32 subjek** (24 Parkinson, 8 sehat). Kode subjek diambil dari `name` dengan regex `_(S\d+)_`. Kodenya S01..S50, tidak berurutan.
  Dokumentasi UCI menyebut 31 subjek, tetapi data memuat 32 kode unik. Penelitian memakai 32.
- Tidak ada missing value. Kolom `name` bukan fitur, hanya sumber kode subjek.

## Keputusan metode (WAJIB diikuti)
1. **Validasi: Repeated Nested Stratified Group CV.**
   - Outer: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)`, groups = subjek.
   - Inner: `StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)` di dalam outer train saja.
   - Diulang 10x, seed 42..51 → 50 hasil per skenario. Semua skenario memakai seed yang sama sehingga fold-nya identik (berpasangan, dibutuhkan untuk uji statistik).
   - Satu subjek tidak boleh muncul di train dan test sekaligus. Tambahkan `assert` untuk mengeceknya.
2. **Urutan per fold (data latih saja):** StandardScaler (fit di train) → LOF (buang outlier) → SMOTE → model.
   - Data validasi/test HANYA di-transform oleh scaler. **Tidak pernah** kena LOF atau SMOTE.
   - Implementasi: `imblearn.pipeline.Pipeline` supaya LOF/SMOTE otomatis hanya jalan saat fit. LOF dibuat sebagai `FunctionSampler` (`LocalOutlierFactor.fit_predict` lalu buang baris -1).
3. **LOF di-tuning** di inner loop: `n_neighbors` {5,10,15,20,30} × `contamination` {0.01,0.03,0.05,0.10} = 20.
4. **SMOTE TIDAK di-tuning:** `k_neighbors=5` (adaptif `min(5, n_minoritas-1)` hanya sebagai pengaman), `sampling_strategy=1.0` (1:1), `random_state=42`.
5. **Model:**
   - SVM: `SVC(probability=True, random_state=42)`, grid C {0.1,1,10,100} × gamma {scale,auto,0.001,0.01} × kernel {rbf,linear} = 32.
   - KNN: `n_neighbors` {3,5,7,9,11}, jarak Euclidean.
   - Ensemble: `VotingClassifier(voting="soft")` SVM + KNN, bobot (w_svm, w_knn) dari 0.1:0.9 sampai 0.9:0.1 = 9.
6. **Kriteria pemilihan hyperparameter = `balanced_accuracy`** (semua GridSearchCV). Bukan accuracy.
7. **Tuning bertahap untuk ensemble** (di inner loop):
   - Tahap A: LOF + SVM (20×32 = 640)
   - Tahap B: LOF + KNN (20×5 = 100)
   - Tahap C: SVM & KNN dikunci dari A dan B, cari LOF + bobot voting (20×9 = 180). Total 920 (bukan 28.800).
   - Skenario tanpa LOF: grid LOF dilewati (32 / 5 / 9).
   - LOF final dan bobot diambil dari tahap C.
8. **Metrik per outer fold:** balanced accuracy (UTAMA), accuracy, precision, recall (= sensitivity), specificity (TN/(TN+FP)), F1, ROC-AUC,
   MCC (`matthews_corrcoef`) dan G-mean (√(recall × specificity)) — dua terakhir tambahan arahan dosen 2026-10-20 — serta TN/FP/FN/TP.
   Catat juga parameter terpilih, jumlah baris per kelas sebelum/sesudah LOF dan SMOTE, dan waktu jalan.
9. **Uji statistik** (notebook 03): corrected resampled t-test (Nadeau-Bengio, versi repeated k-fold):
   `t = mean(d) / sqrt((1/(k*r) + n_test/n_train) * var(d))`, k=5, r=10, df = k*r - 1, d = selisih balanced accuracy per fold berpasangan.
   n_test/n_train = rata-rata ukuran fold. Koreksi **Holm** untuk 6 perbandingan utama, alpha 0.05.
10. **Arahan dosen (2026-10-20):**
   - **Judul TETAP** (tidak berubah).
   - **Seluruh kombinasi harus lengkap** → tambah skenario urutan **SMOTE → LOF** (S13–S15), yaitu
     StandardScaler → SMOTE → LOF → model. Di config: kunci `"urutan": "smote_lof"`; bila kunci tidak ada,
     urutan bawaan `config.DEFAULT_URUTAN = "lof_smote"` (skenario lama tidak diubah).
     `build_pipeline(..., urutan=...)`: nama step tetap (scaler/lof/smote/clf), hanya posisinya yang berubah.
     Kolom baru di per_fold: `urutan`, `lof_dibuang_sintetis` (baris sintetis yang dibuang LOF; kosong untuk lof_smote).
   - **Metrik tambahan: MCC dan G-mean** (ditaruh SETELAH 7 metrik lama). Untuk 13 skenario lama, kolom `mcc` dan
     `g_mean` ditambahkan oleh `pipeline.update_metrics()` dari `predictions.csv` (tanpa melatih ulang; metrik lama
     dicek identik, kolom lain tidak berubah).
   - **`config.ORDER_COMPARISONS`**: S05 vs S13, S06 vs S14, S07 vs S15 → keluarga uji TERPISAH dengan koreksi Holm
     sendiri (3 perbandingan) di notebook 03. `MAIN_COMPARISONS` dan `EXTRA_COMPARISONS` tidak berubah.

## 15 skenario (+1 tambahan) — lihat `src/config.py` → `SCENARIOS`
| Folder | LOF | SMOTE | Urutan | Model |
|---|---|---|---|---|
| S01_SVM | ✗ | ✗ | – | SVM |
| S02_KNN | ✗ | ✗ | – | KNN |
| S03_LOF_SVM | ✓ | ✗ | – | SVM |
| S04_LOF_KNN | ✓ | ✗ | – | KNN |
| S05_LOF_SMOTE_SVM | ✓ | ✓ | LOF → SMOTE | SVM |
| S06_LOF_SMOTE_KNN | ✓ | ✓ | LOF → SMOTE | KNN |
| **S07_LOF_SMOTE_Ensemble** | ✓ | ✓ | LOF → SMOTE | Ensemble (model usulan) |
| S08_Ensemble | ✗ | ✗ | – | Ensemble |
| S09_LOF_Ensemble | ✓ | ✗ | – | Ensemble |
| S10_SMOTE_SVM | ✗ | ✓ | – | SVM |
| S11_SMOTE_KNN | ✗ | ✓ | – | KNN |
| S12_SMOTE_Ensemble | ✗ | ✓ | – | Ensemble |
| S13_SMOTE_LOF_SVM | ✓ | ✓ | SMOTE → LOF | SVM (arahan dosen 2026-10-20) |
| S14_SMOTE_LOF_KNN | ✓ | ✓ | SMOTE → LOF | KNN (arahan dosen 2026-10-20) |
| S15_SMOTE_LOF_Ensemble | ✓ | ✓ | SMOTE → LOF | Ensemble (arahan dosen 2026-10-20) |
| T01_LOF_SVM_ClassWeight | ✓ | ✗ | – | SVM `class_weight="balanced"` (pembanding S05) |

**6 perbandingan utama:** S08 vs S09, S12 vs S07 (pengaruh LOF); S08 vs S12, S09 vs S07 (pengaruh SMOTE); S07 vs S05, S07 vs S06 (ensemble vs model tunggal). Tambahan: S05 vs T01.
**3 perbandingan urutan (`ORDER_COMPARISONS`, Holm sendiri):** S05 vs S13, S06 vs S14, S07 vs S15.

## Struktur folder
```
TA_MODEL/
├── CLAUDE.md
├── data/raw/Data_set_justin.csv      ← data asli, JANGAN diubah
├── data/processed/                   ← parkinsons_clean.csv (data + kolom subject)
├── src/                              ← fungsi (.py), di-import oleh notebook
│   ├── config.py        ✅ SELESAI (semua pengaturan)
│   ├── data.py          ✅ SELESAI: extract_subject(), load_clean_data() → X, y, groups, feature_names
│   ├── preprocessing.py ✅ SELESAI: LOF sampler, SMOTE adaptif, build_pipeline(urutan=...), resampling_summary()
│   ├── models.py        ✅ SELESAI: make_svm(), make_knn(), make_ensemble(), make_model()
│   ├── tuning.py        ✅ SELESAI: make_inner_cv(), run_grid(), tune() A/B/C, make_final_pipeline()
│   ├── evaluation.py    ✅ SELESAI: compute_metrics() (+MCC, G-mean), summarize_folds(), metrics_from_predictions(),
│   │                       METRIC_NAMES (= METRIC_NAMES_LAMA + METRIC_NAMES_BARU), METRIC_LABELS
│   ├── pipeline.py      ✅ SELESAI: run_scenario(): repeat 10x + outer loop, load_results(), update_metrics()
│   └── statistik.py     ✅ SELESAI: corrected_resampled_ttest(), holm(), compare_family()
├── notebooks/
│   ├── 01_data_cleaning.ipynb   ← load, cek, ekstrak subjek, simpan ke processed
│   ├── 02_eda.ipynb             ← deskriptif saja (Tabel 3.2, Gambar 3.2, IQR, korelasi)
│   └── 03_perbandingan.ipynb    ← gabung hasil, mean±std, uji statistik, grafik
├── experiments/S01..S15, T01/
│   ├── run.ipynb        ← panggil run_scenario(**config.SCENARIOS["<nama folder>"])
│   └── results/         ← per_fold.csv, best_params, dll.
└── results/             ← hasil gabungan untuk Bab 4
```

## Aturan penulisan kode
- **Notebook (.ipynb):** satu langkah = satu cell kode, dengan cell markdown judul di atasnya
  (`# 01 · Judul notebook`, lalu `## 1. ...`, `## 2. ...`). Jangan menumpuk semua kode di satu cell.
  Setiap cell sebaiknya mencetak hasil yang bisa dicek (shape, jumlah, `assert`).
- **File .py di src/:** bagi per bagian dengan header komentar
  `# ====...` / `# 1. NAMA BAGIAN` / `# ====...`, satu fungsi per bagian.
  Beri docstring singkat: masukan, keluaran, dan langkah flowchart yang diwakili.
- Semua angka (path, seed, grid, fold) diambil dari `src/config.py`. **Jangan hard-code** di notebook.
- Import dari notebook: tambahkan root proyek ke `sys.path`, misalnya:
  ```python
  import sys
  from pathlib import Path
  ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src").exists())
  sys.path.insert(0, str(ROOT))
  from src import config
  ```
- Simpan hasil ke file (CSV/PNG) supaya tidak hilang saat kernel restart.
- Setelah satu tahap selesai, sarankan Jaypee `git commit`.

## Urutan kerja (ikuti flowchart)
1. ✅ Start → `src/config.py` (dibuat ulang 2026-10-14; cek `python -m src.config`: LOF=20, SVM=32, KNN=5, bobot=9, A/B/C=640/100/180, total 920, 13 skenario)
2. ✅ Load Dataset → Data Cleaning → Extract Subject ID → `notebooks/01_data_cleaning.ipynb` + `src/data.py`
   (selesai 2026-10-15; lulus: 195×24, 0 missing, 0 duplikat, 147:48, 32 subjek, 24:8, satu subjek satu label,
   `load_clean_data()` → X (195, 22), y (195,), groups (195,); data bersih di `data/processed/parkinsons_clean.csv`)
3. ✅ EDA → `notebooks/02_eda.ipynb` (hanya deskriptif, tidak memengaruhi model)
   (selesai 2026-10-17; output tabel & gambar di `results/eda/`)
4. ✅ Scaler/LOF/SMOTE → `src/preprocessing.py` (cek: data test tidak berubah)
   (selesai 2026-10-17; `python -m src.preprocessing` → uji a–i 9/9 LULUS. Isi: `LOFOutlierRemover`,
   `AdaptiveSMOTE`, `build_pipeline()` dengan step tetap scaler/lof/smote/clf, `resampling_summary()`)
5. ✅ SVM/KNN/Ensemble → `src/models.py`
   (selesai 2026-10-17; `python -m src.models` → uji a–h 8/8 LULUS. Isi: `make_svm`, `make_knn`, `make_ensemble`
   (sub-model bernama "svm" & "knn"), `make_model`. FutureWarning `probability` dibungkam HANYA untuk pesan itu
   (juga di proses paralel joblib lewat PYTHONWARNINGS), dan ada error jelas bila sklearn >= 1.11)
6. ✅ Metrik → `src/evaluation.py` (cek: tebak "Parkinson" semua → recall 1, specificity 0, bal. acc 0.5)
   (selesai 2026-10-17; `python -m src.evaluation` → uji a–h 8/8 LULUS. Isi: `compute_metrics`, `summarize_folds`
   (std sampel ddof=1, NaN dilewati), `METRIC_NAMES`, `METRIC_LABELS`)
7. ✅ Inner loop + tuning A/B/C → `src/tuning.py` (cek: 640/100/180, tidak ada subjek bocor)
   (selesai 2026-10-17; `python -m src.tuning` → uji a–h 8/8 LULUS. Isi: `make_inner_cv`, grid dari config,
   `run_grid` (refit=False), `tune()` bertahap A/B/C, `make_final_pipeline()`. Inner validation min. 2 subjek sehat
   di 150 inner fold. Waktu terukur ulang: ~8–10 dtk/fold untuk 640 kandidat, ~11 dtk untuk 920
   → perkiraan total 13 skenario × 50 fold ≈ 45–60 menit, batas atas bila ada lonjakan ±10 jam)
8. ✅ Outer loop + repeat 10x → `src/pipeline.py` (`run_scenario`)
   (selesai 2026-10-17; `python -m src.pipeline` → uji a–g 7/7 LULUS, semua uji menulis ke folder temp.
   Output per skenario: `per_fold.csv`, `predictions.csv`, `metadata.json`; disimpan tiap 1 fold, resume aman.
   Kolom tambahan `n_test_subjects_sehat`. `load_results()` untuk notebook 03)
9. ✅ Smoke test: 1 skenario × 1 repeat (cek error + catat waktu)
   (selesai 2026-10-17; S07 × 1 ulangan = 56,6 dtk (±11 dtk/fold) → 10 ulangan ≈ 9–10 menit.
   Hasil 1 ulangan: bal. acc 0,668 ± 0,105, spesifisitas 0,517 ± 0,314; bobot terpilih berubah-ubah
   antara [0.1, 0.9] dan [0.9, 0.1])
10. Jalankan 13 notebook `experiments/*/run.ipynb` (cek: 50 baris tiap skenario, fold identik)
   - **10a ✅ Notebook run dibuat** (2026-10-20): 13 `run.ipynb` berstruktur sama (17 cell, beda hanya `SCENARIO`),
     memanggil `run_scenario(SCENARIO)` (resume=True). Diuji penuh hanya di S01_SVM: 50 baris, predictions 1950 baris,
     bal. acc 0,6563 ± 0,1988, ±57 detik. `experiments/S01_SVM/results/` kini berisi hasil S01 (belum di-commit).
   - **10b ✅ 13 skenario awal dijalankan** (commit `3cc1ed5`). Perintah per skenario (dari folder TA_MODEL, PowerShell):
     `.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 experiments\<SKENARIO>\run.ipynb`
     (pesan `KeyError ... joblib_memmapping_folder` di akhir adalah noise joblib di Windows, hasil tetap benar;
     cek exit code 0 dan cell "LENGKAP")
   - **10c ✅ Arahan dosen 2026-10-20** (belum di-commit): S13–S15 (SMOTE → LOF) dijalankan, masing-masing 50 fold
     (S13 19,4 mnt, S14 2,5 mnt, S15 30,2 mnt; urutan SMOTE → LOF ±3x lebih lambat). Kolom `mcc` & `g_mean`
     ditambahkan ke 13 skenario lama lewat `update_metrics` (metrik lama identik, kolom lain identik dengan git HEAD).
     13 notebook lama dieksekusi ulang (resume, tidak ada fold dihitung, metadata.json lama tidak berubah).
     Fold identik di ke-16 skenario. Uji: preprocessing 13/13, models 8/8, evaluation 10/10, tuning 9/9, pipeline 10/10.
     Perilaku baru `run_scenario`: bila semua fold sudah ada, tidak ada file yang ditulis (metadata run asli utuh).
11. ✅ `notebooks/03_perbandingan.ipynb`: mean±std, uji statistik + Holm, boxplot, frekuensi parameter
   (selesai 2026-10-21, belum di-commit). `src/statistik.py`: `corrected_resampled_ttest` (d = B − A, J = 50,
   ratio = rata-rata n_test/(195 − n_test) ≈ 0,250), `holm`, `compare_family`; `python -m src.statistik` → 6/6 LULUS
   (statsmodels tidak terpasang, pembanding statsmodels dilewati). Notebook hanya MEMBACA experiments/.
   Keluaran di `results/perbandingan/`: tabel_ringkasan(.csv, _urut_ba, _word, _word_urut_ba), peringkat.csv,
   terbaik_per_metrik.csv, uji_utama / uji_urutan / uji_tambahan (.csv + _word.csv), ringkasan_lof_smote.csv,
   frekuensi_hyperparameter.csv, distribusi_bobot_voting.csv, analisis_per_subjek.csv, ringkasan_akhir.md, dan 7 PNG
   (gambar_boxplot_ba, gambar_recall_spesifisitas, gambar_heatmap_metrik, gambar_roc, gambar_confusion_matrix,
   gambar_bobot_voting_s07, gambar_selisih_ba_perbandingan). File `_word.csv`: koma desimal, pemisah `;`, UTF-8 BOM.
   Hasil utama: TIDAK ada perbandingan yang signifikan setelah Holm (BA maupun metrik pendukung); BA tertinggi S05
   (0,718), S07 peringkat 5 BA tetapi peringkat 1 ROC-AUC (0,810).
12. ✅ Rapikan: `pip freeze > requirements.txt`, README, commit & push, cek hasil bisa direproduksi
   (selesai 2026-10-21, belum di-commit: `README.md` baru; `requirements.txt` dibuat ulang = isi sama, 67 paket, ASCII tanpa BOM,
   scikit-learn==1.9.1). Reproducibility (folder temp, hasil asli tidak disentuh): S02 dan S06 (10 ulangan) serta S07 seed 42
   IDENTIK dengan hasil tersimpan (semua metrik, TN/FP/FN/TP, best_params, test_subjects, y_pred, proba_pd; selisih 0);
   notebook 03 pada salinan menghasilkan 17 CSV/MD identik byte per byte. Uji otomatis: preprocessing 13/13, models 8/8,
   evaluation 10/10, tuning 9/9, statistik 6/6, pipeline 10/10, config OK. Ukuran: experiments/ 2,8 MB, results/ 2,7 MB,
   proyek (tanpa .venv/.git) 6,9 MB. `.gitignore` hanya .venv/, __pycache__/, .ipynb_checkpoints/ (hasil ikut ter-commit).
   Catatan: `metadata.json` S01 mencatat "0 dihitung, 50 dilewati" (0,127 dtk) karena notebook S01 dijalankan ulang
   sebelum perilaku "tidak menulis bila semua fold ada" dibuat; waktu asli S01 ±57 dtk. Hasil S01 tidak terpengaruh.

## STATUS AKHIR PROYEK (2026-10-21)
Kode final dan hasil lengkap: 16 skenario × 50 fold, uji statistik selesai, tabel & grafik Bab 4 di `results/perbandingan/`.
**Siap menulis Bab 4-5.** Temuan utama: tidak ada perbandingan yang signifikan setelah Holm (balanced accuracy maupun metrik
pendukung); BA tertinggi S05 (0,718), S07 peringkat 5 BA tetapi peringkat 1 ROC-AUC (0,810); urutan LOF→SMOTE cenderung lebih baik
daripada SMOTE→LOF (tidak signifikan). Jangan ubah kode di `src/` atau hasil di `experiments/` tanpa tanya Jaypee.

## Versi library (JANGAN di-upgrade)
- **scikit-learn dikunci di 1.9.1.** Jangan `pip install -U scikit-learn`. Penelitian memakai `SVC(probability=True)`
  (Platt scaling, sesuai proposal) yang sudah deprecated di 1.9 dan dihapus di 1.11. `src/models.py` akan error
  jika versinya >= 1.11. Pertahankan versi di `requirements.txt` (pip freeze) agar hasil bisa direproduksi.

## Batasan yang sudah diketahui (untuk Bab 4/5)
- Tiap outer test fold hanya berisi 1–2 subjek sehat → variansi tinggi (karena itu repeat 10x).
- SMOTE: inner train hanya punya ±24–30 baris sehat dari 4–5 subjek, dan sebagian besar tetangga terdekatnya berasal dari subjek yang sama → keragaman data sintetis rendah. Karena itu ada analisis T01.
