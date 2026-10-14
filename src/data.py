"""
data.py
=======
Fungsi untuk menyiapkan data UCI Parkinsons.
Langkah flowchart: LOAD DATASET -> DATA CLEANING -> EXTRACT SUBJECT ID

Isi:
    1. extract_subject(names)  -> kode subjek (S01, S02, ...) dari kolom name
    2. load_clean_data()       -> X, y, groups, feature_names dari data bersih

Semua path, nama kolom, dan angka cek diambil dari src/config.py.
"""

import numpy as np
import pandas as pd

from src import config


# =====================================================================
# 1. EKSTRAK KODE SUBJEK
# =====================================================================
def extract_subject(names):
    """Ambil kode subjek dari kolom name.

    Langkah flowchart: EXTRACT SUBJECT ID.
    Contoh: "phon_R01_S01_1" -> "S01".

    Masukan : names  -> pandas Series (atau list) berisi isi kolom name.
    Keluaran: pandas Series berisi kode subjek, panjang sama dengan names.
    Error   : ValueError jika ada baris yang tidak cocok dengan
              config.SUBJECT_PATTERN (supaya tidak ada subjek yang hilang diam-diam).
    """
    names = pd.Series(names)
    subjects = names.str.extract(config.SUBJECT_PATTERN, expand=False)

    tidak_cocok = names[subjects.isna()]
    if len(tidak_cocok) > 0:
        raise ValueError(
            f"{len(tidak_cocok)} baris tidak cocok dengan pola "
            f"{config.SUBJECT_PATTERN!r}, contoh: {tidak_cocok.head().tolist()}"
        )
    return subjects.rename(config.SUBJECT_COL)


# =====================================================================
# 2. MEMBACA DATA BERSIH
# =====================================================================
def load_clean_data():
    """Baca data bersih dan pisahkan menjadi fitur, label, dan grup subjek.

    Langkah flowchart: LOAD DATASET (versi bersih, dipakai semua skenario).

    Masukan : tidak ada (path diambil dari config.DATA_CLEAN,
              file dibuat oleh notebooks/01_data_cleaning.ipynb).
    Keluaran:
        X             -> numpy float, bentuk (195, 22), fitur akustik saja
        y             -> numpy int, bentuk (195,), 1 = Parkinson, 0 = sehat
        groups        -> numpy, bentuk (195,), kode subjek per baris (untuk GroupKFold)
        feature_names -> list 22 nama fitur, urutannya sama dengan kolom X
    """
    df = pd.read_csv(config.DATA_CLEAN)

    # Kolom name, status, subject bukan fitur -> dibuang dari X
    non_fitur = [config.NAME_COL, config.TARGET_COL, config.SUBJECT_COL]
    feature_names = [c for c in df.columns if c not in non_fitur]

    X = df[feature_names].to_numpy(dtype=float)
    y = df[config.TARGET_COL].to_numpy(dtype=int)
    groups = df[config.SUBJECT_COL].to_numpy(dtype=str)

    # Cek bentuk data sesuai "kunci jawaban" di config.EXPECTED
    exp = config.EXPECTED
    assert X.shape == (exp["n_rows"], exp["n_features"]), f"Bentuk X salah: {X.shape}"
    assert y.shape == (exp["n_rows"],), f"Bentuk y salah: {y.shape}"
    assert groups.shape == (exp["n_rows"],), f"Bentuk groups salah: {groups.shape}"
    assert (y == 1).sum() == exp["n_pd_rows"], "Jumlah baris Parkinson salah"
    assert (y == 0).sum() == exp["n_healthy_rows"], "Jumlah baris sehat salah"
    assert len(np.unique(groups)) == exp["n_subjects"], "Jumlah subjek salah"

    return X, y, groups, feature_names
