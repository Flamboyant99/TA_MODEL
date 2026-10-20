# Peningkatan Performa Model Voting Ensemble SVM-KNN untuk Prediksi Penyakit Parkinson Berbasis Penghapusan Noise dan Penyeimbangan Kelas

Tugas Akhir S1 Sains Data, Telkom University.

- **Mahasiswa:** Adrian Jastin Prayoga (Jaypee), NIM 103052330027
- **Pembimbing:** Dr. Nur Ghaniaviyanto Ramadhan (P1), Dr. Fhira Nhita (P2)

## Ringkasan metode

- **Data:** UCI Parkinsons, 195 rekaman suara, 22 fitur akustik, 147 Parkinson : 48 sehat. Rekaman berasal dari
  **32 subjek** (24 Parkinson, 8 sehat); kode subjek diambil dari kolom `name` (regex `_(S\d+)_`).
- **Validasi:** Repeated Nested Stratified Group CV per subjek.
  - Outer: `StratifiedGroupKFold` 5 fold. Inner: `StratifiedGroupKFold` 3 fold di dalam outer train.
  - Diulang 10 kali (seed 42-51), sehingga setiap skenario menghasilkan 50 hasil. Semua skenario memakai fold yang
    identik (berpasangan). Satu subjek tidak pernah ada di data latih dan data uji sekaligus.
- **Urutan per fold (hanya data latih):** StandardScaler -> LOF (buang outlier) -> SMOTE -> model.
  Data uji hanya melewati scaler. Skenario S13-S15 membalik urutannya (SMOTE -> LOF) atas arahan dosen.
- **LOF** di-tuning (`n_neighbors` x `contamination` = 20 kombinasi). **SMOTE tidak di-tuning** (k=5, rasio 1:1).
- **Model:** SVM (32 kombinasi), KNN (5 kombinasi), dan Soft Voting SVM-KNN dengan 9 pasang bobot.
  Ensemble di-tuning bertahap (A: LOF+SVM, B: LOF+KNN, C: LOF+bobot) dengan total 920 kandidat.
- **Kriteria pemilihan hyperparameter:** balanced accuracy. Metrik laporan: balanced accuracy (utama), accuracy,
  precision, recall, specificity, F1, ROC-AUC, MCC, G-mean.
- **Uji statistik:** corrected resampled t-test (Nadeau-Bengio) pada selisih balanced accuracy per fold berpasangan,
  koreksi Holm di dalam tiap keluarga perbandingan, alpha 0,05.

## Struktur folder

```
TA_MODEL/
├── README.md, CLAUDE.md, requirements.txt
├── data/
│   ├── raw/Data_set_justin.csv          data asli (tidak diubah)
│   └── processed/parkinsons_clean.csv   data + kolom subject
├── src/                                 semua fungsi (dipanggil notebook)
├── notebooks/                           01 cleaning, 02 EDA, 03 perbandingan
├── experiments/<skenario>/              run.ipynb + results/ (per_fold.csv, predictions.csv, metadata.json)
└── results/
    ├── eda/                             tabel & gambar EDA (Bab 3)
    └── perbandingan/                    tabel, uji statistik, dan grafik (Bab 4)
```

| File `src/` | Fungsi |
|---|---|
| `config.py` | Semua pengaturan: path, seed, fold, grid, SMOTE, 16 skenario, daftar perbandingan uji |
| `data.py` | `extract_subject()`, `load_clean_data()` -> X, y, groups, nama fitur |
| `preprocessing.py` | LOF sebagai sampler, SMOTE adaptif, `build_pipeline()` (urutan `lof_smote` / `smote_lof`), `resampling_summary()` |
| `models.py` | `make_svm()`, `make_knn()`, `make_ensemble()`, `make_model()`; pengaman versi sklearn |
| `tuning.py` | Inner split, grid, `tune()` (satu tahap atau bertahap A/B/C), `make_final_pipeline()` |
| `evaluation.py` | `compute_metrics()`, `summarize_folds()`, `metrics_from_predictions()` |
| `pipeline.py` | `run_scenario()` (10 ulangan x 5 outer fold, simpan tiap fold, resume), `load_results()`, `update_metrics()` |
| `statistik.py` | `corrected_resampled_ttest()`, `holm()`, `compare_family()` |

## Instalasi

Lingkungan yang dipakai: Windows, PowerShell, **Python 3.12**, **scikit-learn 1.9.1**.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

> **Jangan upgrade scikit-learn.** Penelitian memakai `SVC(probability=True)` (Platt scaling) yang sudah
> deprecated di 1.9 dan dihapus di 1.11. `src/models.py` akan berhenti dengan pesan error bila versinya >= 1.11.
> Satu-satunya peringatan yang disembunyikan adalah FutureWarning tentang parameter `probability` itu.

## Cara menjalankan (berurutan)

Semua perintah dijalankan dari folder `TA_MODEL` di PowerShell. Pesan `KeyError ... joblib_memmapping_folder`
di akhir eksekusi adalah noise joblib di Windows; hasil tetap benar (cek kode keluar 0 dan cell `LENGKAP`).

1. **Data cleaning dan EDA**
   ```powershell
   .\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks\01_data_cleaning.ipynb
   .\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks\02_eda.ipynb
   ```
2. **16 skenario** (ganti `<SKENARIO>` dengan nama folder di tabel di bawah, mis. `S07_LOF_SMOTE_Ensemble`)
   ```powershell
   .\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 experiments\<SKENARIO>\run.ipynb
   ```
   Hasil disimpan setiap 1 fold selesai. Bila terhenti, jalankan perintah yang sama lagi: fold yang sudah ada dilewati.
3. **Perbandingan dan uji statistik**
   ```powershell
   .\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks\03_perbandingan.ipynb
   ```

**Perkiraan waktu** (dari `metadata.json` tiap skenario, komputer 12 core, `n_jobs=-1`):

| Skenario | Waktu | Skenario | Waktu |
|---|---|---|---|
| S01 | sekitar 1 menit | S09 | 5,7 menit |
| S02 | 0,5 menit | S10 | 0,4 menit |
| S03 | 6,9 menit | S11 | 0,2 menit |
| S04 | 0,5 menit | S12 | 0,5 menit |
| S05 | 5,4 menit | S13 | 19,4 menit |
| S06 | 0,6 menit | S14 | 2,5 menit |
| S07 | 6,9 menit | S15 | 30,2 menit |
| S08 | 0,5 menit | T01 | 3,7 menit |

Total sekitar 85 menit. Urutan SMOTE -> LOF (S13-S15) sekitar 3 kali lebih lambat karena LOF memproses data
yang sudah bertambah oleh data sintetis. Notebook 03 hanya membaca hasil (tidak melatih model) dan selesai dalam
beberapa detik.

## 16 skenario

Dari `config.SCENARIOS`. S07 adalah model usulan.

| Skenario | LOF | SMOTE | Urutan | Model |
|---|---|---|---|---|
| S01_SVM | tidak | tidak | - | SVM |
| S02_KNN | tidak | tidak | - | KNN |
| S03_LOF_SVM | ya | tidak | - | SVM |
| S04_LOF_KNN | ya | tidak | - | KNN |
| S05_LOF_SMOTE_SVM | ya | ya | LOF -> SMOTE | SVM |
| S06_LOF_SMOTE_KNN | ya | ya | LOF -> SMOTE | KNN |
| **S07_LOF_SMOTE_Ensemble** | ya | ya | LOF -> SMOTE | Ensemble SVM-KNN |
| S08_Ensemble | tidak | tidak | - | Ensemble SVM-KNN |
| S09_LOF_Ensemble | ya | tidak | - | Ensemble SVM-KNN |
| S10_SMOTE_SVM | tidak | ya | - | SVM |
| S11_SMOTE_KNN | tidak | ya | - | KNN |
| S12_SMOTE_Ensemble | tidak | ya | - | Ensemble SVM-KNN |
| S13_SMOTE_LOF_SVM | ya | ya | SMOTE -> LOF | SVM |
| S14_SMOTE_LOF_KNN | ya | ya | SMOTE -> LOF | KNN |
| S15_SMOTE_LOF_Ensemble | ya | ya | SMOTE -> LOF | Ensemble SVM-KNN |
| T01_LOF_SVM_ClassWeight | ya | tidak | - | SVM `class_weight="balanced"` (pembanding S05) |

Perbandingan uji: 6 perbandingan utama (`MAIN_COMPARISONS`, Holm), 3 perbandingan urutan
(`ORDER_COMPARISONS`, Holm terpisah), dan 1 perbandingan tambahan S05 vs T01 (`EXTRA_COMPARISONS`, tanpa koreksi).

## Hasil untuk Bab 3 dan Bab 4

- **Bab 3 (EDA):** `results/eda/` (Tabel 3.1-3.3, Gambar 3.2, outlier, korelasi).
- **Bab 4:** `results/perbandingan/`
  - `tabel_ringkasan*.csv` (mean ± std 9 metrik; `_word.csv` memakai koma desimal dan pemisah `;`)
  - `uji_utama*.csv`, `uji_urutan*.csv`, `uji_tambahan*.csv` (uji statistik)
  - `peringkat.csv`, `terbaik_per_metrik.csv`, `ringkasan_lof_smote.csv`, `frekuensi_hyperparameter.csv`,
    `distribusi_bobot_voting.csv`, `analisis_per_subjek.csv`, `ringkasan_akhir.md`
  - 7 grafik `gambar_*.png` (boxplot, recall vs spesifisitas, heatmap, ROC, confusion matrix, bobot voting, selisih per fold)

## Uji otomatis

Tiap file `src/` punya uji otomatis yang mencetak LULUS/GAGAL:

```powershell
.\.venv\Scripts\python.exe -m src.config
.\.venv\Scripts\python.exe -m src.preprocessing
.\.venv\Scripts\python.exe -m src.models
.\.venv\Scripts\python.exe -m src.evaluation
.\.venv\Scripts\python.exe -m src.tuning       # sekitar 3 menit
.\.venv\Scripts\python.exe -m src.statistik
.\.venv\Scripts\python.exe -m src.pipeline     # sekitar 7 menit; menulis ke folder sementara
```

`src.pipeline` hanya membaca `experiments/` dan menulis ke folder sementara, sehingga hasil asli tidak berubah.

## Batasan yang perlu dicatat

- Setiap outer test fold hanya berisi 1-2 subjek sehat, sehingga variansi antar fold besar (karena itu 10 ulangan).
- SMOTE bekerja pada sedikit data sehat: 36-42 baris di outer train, dan sekitar 24-30 baris dari 4-5 subjek di
  inner train. Tetangga terdekatnya sebagian besar berasal dari subjek yang sama, sehingga keragaman data sintetis
  rendah. Karena itu ada skenario T01 (class_weight tanpa data sintetis).
