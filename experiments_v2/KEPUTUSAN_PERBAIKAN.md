# Keputusan perbaikan probabilitas SVM (versi 2)

Ditulis 9 Desember 2026, sebelum running ulang. Dokumen ini tidak diubah setelah hasil v2 keluar.

## Masalah yang ditemukan (hasil v1)
- Di 35 dari 50 fold S05, tuning memilih SVM sangat lunak (C = 0,1; gamma = 0,001).
- Di fold-fold itu, probabilitas dari SVC(probability=True) (Platt scaling bawaan libsvm) hampir konstan: rentang median 0,02. Ada 6 fold yang arahnya terbalik dan 5 fold yang nilainya sama untuk semua pasien.
- Contoh: S05 seed 51 fold 2, AUC dari skor keputusan 0,997 tetapi AUC dari probabilitas 0,003.
- SVM tunggal tidak terpengaruh karena tebakannya memakai tanda skor keputusan.
- Soft voting memakai probabilitas, sehingga di fold tersebut ensemble praktis sama dengan KNN. Semua 9 pasangan bobot seri, dan aturan seri memilih 0,1 : 0,9 (25 dari 29 kemunculan 0,1 : 0,9 di S07 terjadi di fold dengan SVM lunak).

## Perubahan (satu-satunya)
- Probabilitas SVM dihitung dengan CalibratedClassifierCV(SVC, method="sigmoid", cv=StratifiedKFold(5, shuffle=True, random_state=42), ensemble=False). Metodenya tetap Platt scaling; yang diganti hanya implementasinya. CalibratedClassifierCV adalah pengganti resmi probability=True yang ditandai deprecated di scikit-learn 1.9.
- Tebakan (predict) SVM tetap dari tanda skor keputusan SVC yang sama, jadi perilaku SVM tunggal pada metrik berbasis tebakan tidak berubah.
- Pengecekan tanpa label pada 50 fold S05: 0 fold terbalik, 0 fold konstan.

## Yang tidak berubah
Data, pembagian fold (seed 42 sampai 51), grid hyperparameter, staged tuning, LOF, SMOTE, KNN, 9 pasangan bobot, aturan seri (kandidat pertama), metrik, uji t terkoreksi, dan koreksi Holm.

## Cakupan
Semua skenario yang memakai SVM: S01, S03, S05, S07, S08, S09, S10, S12, S13, S15, T01.
Skenario KNN tunggal (S02, S04, S06, S11, S14) tidak dijalankan ulang karena tidak memakai SVM.

## Aturan
1. Dijalankan satu kali dengan pengaturan di atas.
2. Hasil dilaporkan apa adanya, baik ensemble unggul maupun tidak.
3. Hasil v1 tetap disimpan dan dilaporkan sebagai pembanding.

## Dugaan sebelum running
- SVM tunggal: BA, recall, specificity, dan metrik berbasis tebakan lain sama dengan v1; AUC berubah.
- Ensemble: bobot terpilih lebih beragam, hasil tidak lagi kembar dengan KNN. Arah perubahan BA belum pasti.
