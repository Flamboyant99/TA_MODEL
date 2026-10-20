### Ringkasan hasil (16 skenario × 50 fold, uji utama: balanced accuracy, α = 0,05)

**RM 1 — Pengaruh penghapusan noise (LOF) terhadap ensemble SVM-KNN**
- **S09 vs S08** — Pengaruh LOF (tanpa SMOTE): balanced accuracy 0,632 → 0,628 (selisih -0,004), t = -0,095, p = 0,9247, p Holm = 1,0000 → **tidak signifikan** (naik di 19 fold, turun di 10 fold).
- **S07 vs S12** — Pengaruh LOF (dengan SMOTE): balanced accuracy 0,668 → 0,691 (selisih +0,023), t = 0,331, p = 0,7417, p Holm = 1,0000 → **tidak signifikan** (naik di 25 fold, turun di 20 fold).

Tidak ada bukti statistik bahwa LOF mengubah balanced accuracy secara bermakna (arah rata-rata: tidak konsisten; selisih masih dalam variasi antar fold).

**RM 2 — Pengaruh penyeimbangan kelas (SMOTE) terhadap ensemble SVM-KNN**
- **S12 vs S08** — Pengaruh SMOTE (tanpa LOF): balanced accuracy 0,632 → 0,668 (selisih +0,036), t = 0,553, p = 0,5827, p Holm = 1,0000 → **tidak signifikan** (naik di 25 fold, turun di 19 fold).
- **S07 vs S09** — Pengaruh SMOTE (dengan LOF): balanced accuracy 0,628 → 0,691 (selisih +0,063), t = 0,898, p = 0,3737, p Holm = 1,0000 → **tidak signifikan** (naik di 28 fold, turun di 18 fold).

Tidak ada bukti statistik bahwa SMOTE mengubah balanced accuracy secara bermakna (arah rata-rata: naik; selisih masih dalam variasi antar fold).

**RM 3 — Ensemble SVM-KNN (LOF + SMOTE, S07) dibanding model tunggal**
- **S07 vs S05** — Ensemble vs SVM tunggal: balanced accuracy 0,718 → 0,691 (selisih -0,028), t = -0,402, p = 0,6891, p Holm = 1,0000 → **tidak signifikan** (naik di 22 fold, turun di 26 fold).
- **S07 vs S06** — Ensemble vs KNN tunggal: balanced accuracy 0,703 → 0,691 (selisih -0,012), t = -0,466, p = 0,6430, p Holm = 1,0000 → **tidak signifikan** (naik di 7 fold, turun di 9 fold).

Tidak ada bukti statistik bahwa pemakaian ensemble mengubah balanced accuracy secara bermakna (arah rata-rata: turun; selisih masih dalam variasi antar fold). Secara rata-rata, S07 berada di peringkat **5 dari 16**
untuk balanced accuracy (0,691); skenario dengan rata-rata tertinggi adalah
**S05_LOF_SMOTE_SVM** (0,718). ROC-AUC S07 = 0,810
(peringkat 1).

Pada metrik pendukung (spesifisitas, recall, ROC-AUC, MCC, G-mean) juga tidak ada perbedaan yang signifikan setelah koreksi Holm.

**Tambahan — Urutan LOF → SMOTE vs SMOTE → LOF (arahan dosen, Holm terpisah)**
- **S13 vs S05** — Urutan LOF->SMOTE vs SMOTE->LOF (SVM): balanced accuracy 0,718 → 0,618 (selisih -0,101), t = -1,177, p = 0,2447, p Holm = 0,7341 → **tidak signifikan** (naik di 13 fold, turun di 30 fold).
- **S14 vs S06** — Urutan LOF->SMOTE vs SMOTE->LOF (KNN): balanced accuracy 0,703 → 0,693 (selisih -0,010), t = -0,233, p = 0,8169, p Holm = 1,0000 → **tidak signifikan** (naik di 18 fold, turun di 23 fold).
- **S15 vs S07** — Urutan LOF->SMOTE vs SMOTE->LOF (Ensemble): balanced accuracy 0,691 → 0,653 (selisih -0,037), t = -0,539, p = 0,5921, p Holm = 1,0000 → **tidak signifikan** (naik di 18 fold, turun di 28 fold).

Tidak ada bukti statistik bahwa urutan LOF/SMOTE mengubah balanced accuracy secara bermakna (arah rata-rata: turun; selisih masih dalam variasi antar fold). Pada metrik pendukung (spesifisitas, recall, ROC-AUC, MCC, G-mean) juga tidak ada perbedaan yang signifikan setelah koreksi Holm.

**Tambahan — SMOTE vs class_weight (S05 vs T01, tanpa koreksi):** balanced accuracy
0,718 → 0,663, p = 0,4434
→ tidak signifikan.

**Catatan:** simpangan baku antar fold besar (spesifisitas ± 0,332 pada S07)
karena tiap outer test fold hanya berisi 1–2 subjek sehat. Uji terkoreksi Nadeau-Bengio sengaja konservatif
untuk kondisi ini, sehingga selisih rata-rata kecil belum cukup untuk disebut signifikan.
