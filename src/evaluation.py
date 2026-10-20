"""
evaluation.py
=============
Alat penilaian model. Kelas positif = Parkinson (1), kelas negatif = sehat (0).
Langkah flowchart: METRIK PER FOLD

Isi:
    1. METRIC_NAMES, METRIC_LABELS -> urutan metrik dan label bahasa Indonesia
    2. compute_metrics(...)        -> semua metrik untuk satu outer fold
    3. summarize_folds(...)        -> mean dan std metrik dari banyak fold
    4. metrics_from_predictions()  -> hitung ulang metrik per (seed, fold) dari predictions.csv
    5. Uji otomatis                -> jalankan: python -m src.evaluation
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score)


# =====================================================================
# 1. DAFTAR METRIK DAN LABEL
# =====================================================================
# Urutan metrik untuk laporan. balanced_accuracy = metrik UTAMA.
METRIC_NAMES_LAMA = ["balanced_accuracy", "accuracy", "precision", "recall", "specificity", "f1", "roc_auc"]
# Tambahan arahan dosen 2026-10-20 (diletakkan SETELAH metrik lama, urutan lama tetap)
METRIC_NAMES_BARU = ["mcc", "g_mean"]
METRIC_NAMES = METRIC_NAMES_LAMA + METRIC_NAMES_BARU

# Label bahasa Indonesia untuk tabel dan grafik
METRIC_LABELS = {
    "balanced_accuracy": "Balanced Accuracy",
    "accuracy": "Akurasi",
    "precision": "Presisi",
    "recall": "Recall (Sensitivitas)",
    "specificity": "Spesifisitas",
    "f1": "F1-score",
    "roc_auc": "ROC-AUC",
    "mcc": "MCC",
    "g_mean": "G-mean",
}


# =====================================================================
# 2. METRIK SATU FOLD
# =====================================================================
def compute_metrics(y_true, y_pred, y_proba):
    """Hitung semua metrik untuk satu outer fold.

    Langkah flowchart: METRIK PER FOLD.

    Masukan :
        y_true  -> label asli (0 = sehat, 1 = Parkinson)
        y_pred  -> label hasil prediksi model
        y_proba -> probabilitas kelas Parkinson (kolom kelas 1 dari predict_proba)
    Keluaran: dict berisi balanced_accuracy, accuracy, precision, recall, specificity, f1, roc_auc,
              mcc, g_mean, tn, fp, fn, tp, n_test, n_test_pd, n_test_sehat.
    Catatan :
        - confusion matrix memakai labels=[0, 1] supaya urutan TN, FP, FN, TP selalu benar
        - specificity = TN / (TN + FP); NaN jika tidak ada data sehat di test
        - precision memakai zero_division=0 (0 jika model tidak memprediksi Parkinson sama sekali)
        - roc_auc = NaN (+ warning) jika y_true hanya berisi satu kelas
        - mcc = matthews_corrcoef (-1..1; 0 jika model menebak satu kelas saja)
        - g_mean = sqrt(recall x specificity) (0 jika salah satu kelas tidak pernah ditebak benar)
    """
    y_true, y_pred, y_proba = np.asarray(y_true), np.asarray(y_pred), np.asarray(y_proba)

    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel())
    recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan

    if len(np.unique(y_true)) < 2:
        warnings.warn("roc_auc diisi NaN: y_true hanya berisi satu kelas.")
        roc_auc = np.nan
    else:
        roc_auc = roc_auc_score(y_true, y_proba)

    return {
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall": recall,
        "specificity": specificity,
        "f1": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "roc_auc": roc_auc,
        "mcc": matthews_corrcoef(y_true, y_pred),
        "g_mean": float(np.sqrt(recall * specificity)),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "n_test": len(y_true),
        "n_test_pd": int((y_true == 1).sum()),
        "n_test_sehat": int((y_true == 0).sum()),
    }


# =====================================================================
# 3. RINGKASAN BANYAK FOLD
# =====================================================================
def summarize_folds(df, metrics=None):
    """Ringkas hasil banyak fold menjadi mean dan std per metrik.

    Langkah flowchart: METRIK PER FOLD (rekap, dipakai di notebook 03).

    Masukan :
        df      -> DataFrame hasil per fold (satu baris = satu fold, kolom = nama metrik)
        metrics -> daftar metrik yang diringkas (default METRIC_NAMES)
    Keluaran: DataFrame berindeks nama metrik dengan kolom
              label, mean, std, n_fold (jumlah fold yang nilainya ada, NaN tidak dihitung).
    Catatan : std = simpangan baku sampel (ddof=1, bawaan pandas). Nilai NaN dilewati.
    """
    metrics = METRIC_NAMES if metrics is None else metrics
    hasil = pd.DataFrame({
        "label": [METRIC_LABELS.get(m, m) for m in metrics],
        "mean": [df[m].mean() for m in metrics],
        "std": [df[m].std() for m in metrics],
        "n_fold": [int(df[m].count()) for m in metrics],
    }, index=pd.Index(metrics, name="metrik"))
    return hasil


# =====================================================================
# 4. METRIK DARI FILE PREDIKSI
# =====================================================================
def metrics_from_predictions(pred):
    """Hitung ulang metrik tiap (seed, fold) dari tabel prediksi per rekaman.

    Langkah flowchart: METRIK PER FOLD (dihitung ulang dari predictions.csv, tanpa melatih model lagi).

    Masukan : pred -> DataFrame predictions.csv (kolom seed, fold, y_true, y_pred, proba_pd)
    Keluaran: DataFrame satu baris per (seed, fold), urut seed lalu fold, berisi seed, fold
              dan semua keluaran compute_metrics.
    """
    baris = []
    for (seed, fold), p in pred.groupby(["seed", "fold"], sort=True):
        baris.append({"seed": seed, "fold": fold,
                      **compute_metrics(p["y_true"].to_numpy(), p["y_pred"].to_numpy(), p["proba_pd"].to_numpy())})
    return pd.DataFrame(baris)


# =====================================================================
# 5. UJI OTOMATIS (jalankan: python -m src.evaluation)
# =====================================================================
def _run_tests():
    """Uji a-j untuk memastikan metrik dihitung dengan benar (i-j: MCC, G-mean, metrics_from_predictions).

    Masukan : tidak ada (uji h memakai load_clean_data dan satu split outer seed 42).
    Keluaran: True jika semua uji LULUS. Hasil tiap uji dicetak ke layar.
    """
    hasil = {}

    def cek(kode, nama, lulus, detail=""):
        hasil[kode] = bool(lulus)
        print(f"[{'LULUS' if lulus else 'GAGAL'}] {kode}. {nama}")
        if detail:
            print("        " + detail.replace("\n", "\n        "))

    def sama(a, b):
        return bool(np.isclose(a, b, atol=1e-12, equal_nan=True))

    # a. Tebak "Parkinson" untuk semua
    y = np.array([1] * 30 + [0] * 10)
    m = compute_metrics(y, np.ones(40, dtype=int), np.full(40, 0.9))
    ok = (m["recall"] == 1 and m["specificity"] == 0 and m["balanced_accuracy"] == 0.5
          and sama(m["accuracy"], 30 / 40))
    cek("a", "Tebak Parkinson semua: recall 1, specificity 0, bal. acc 0.5, akurasi = proporsi Parkinson", ok,
        f"recall {m['recall']}, specificity {m['specificity']}, balanced_accuracy {m['balanced_accuracy']}, "
        f"accuracy {m['accuracy']} (proporsi Parkinson {30 / 40})")

    # b. Tebakan sempurna
    m = compute_metrics(y, y, y.astype(float))
    ok = all(m[k] == 1 for k in METRIC_NAMES) and (m["fp"], m["fn"]) == (0, 0)
    cek("b", "Tebakan sempurna: semua metrik = 1", ok, str({k: m[k] for k in METRIC_NAMES}))

    # c. Contoh hitung manual: TP=8, FN=2, TN=3, FP=1 (rumus Bab 3.1.10)
    #    Probabilitas dibuat supaya threshold 0.5 menghasilkan tepat TP=8, FN=2, TN=3, FP=1
    p_tp = [0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55]
    p_fn = [0.40, 0.30]
    p_tn = [0.10, 0.20, 0.35]
    p_fp = [0.62]
    proba = np.array(p_tp + p_fn + p_tn + p_fp)
    y_true = np.array([1] * 10 + [0] * 4)
    y_pred = (proba >= 0.5).astype(int)
    TP, FN, TN, FP = 8, 2, 3, 1
    manual = {
        "accuracy": (TP + TN) / (TP + TN + FP + FN),                 # 11/14
        "precision": TP / (TP + FP),                                  # 8/9
        "recall": TP / (TP + FN),                                     # 0.8
        "specificity": TN / (TN + FP),                                # 0.75
        "f1": 2 * TP / (2 * TP + FP + FN),                            # 16/19
        "balanced_accuracy": (TP / (TP + FN) + TN / (TN + FP)) / 2,   # 0.775
        "roc_auc": 35 / 40,   # pasangan (Parkinson, sehat) yang urutannya benar: 10 + 10 + 9 + 6 = 35 dari 40
    }
    m = compute_metrics(y_true, y_pred, proba)
    ok_c = (m["tn"], m["fp"], m["fn"], m["tp"]) == (TN, FP, FN, TP) and all(sama(m[k], v) for k, v in manual.items())
    cek("c", "Contoh manual TP=8, FN=2, TN=3, FP=1 cocok dengan rumus", ok_c,
        "\n".join(f"{k:18}: fungsi {m[k]:.6f} | manual {v:.6f}" for k, v in manual.items())
        + f"\nTN, FP, FN, TP = {m['tn']}, {m['fp']}, {m['fn']}, {m['tp']}")

    # d. balanced_accuracy == (recall + specificity) / 2
    cek("d", "balanced_accuracy == (recall + specificity) / 2",
        sama(m["balanced_accuracy"], (m["recall"] + m["specificity"]) / 2),
        f"{m['balanced_accuracy']:.6f} == ({m['recall']:.4f} + {m['specificity']:.4f}) / 2")

    # e. Sama dengan fungsi sklearn (data acak 60 baris, 3 kali)
    rng = np.random.default_rng(42)
    ok_e, baris = True, []
    for i in range(3):
        yt = rng.integers(0, 2, 60)
        pr = np.clip(yt * 0.3 + rng.random(60) * 0.7, 0, 1)
        yp = (pr >= 0.5).astype(int)
        m = compute_metrics(yt, yp, pr)
        ref = {
            "balanced_accuracy": balanced_accuracy_score(yt, yp),
            "accuracy": accuracy_score(yt, yp),
            "precision": precision_score(yt, yp, zero_division=0),
            "recall": recall_score(yt, yp),
            "f1": f1_score(yt, yp),
            "roc_auc": roc_auc_score(yt, pr),
        }
        ok_i = all(sama(m[k], v) for k, v in ref.items())
        ok_e &= ok_i
        baris.append(f"data acak {i + 1}: cocok sklearn? {ok_i} | bal.acc {m['balanced_accuracy']:.4f}, "
                     f"AUC {m['roc_auc']:.4f}")
    cek("e", "Hasil sama dengan fungsi sklearn", ok_e, "\n".join(baris))

    # f. y_true satu kelas -> roc_auc NaN, tidak error
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = compute_metrics(np.ones(5, dtype=int), np.array([1, 1, 1, 0, 1]), np.array([.9, .8, .7, .4, .6]))
    # sklearn sendiri juga bisa memberi warning (mis. di balanced_accuracy_score), jadi cukup
    # memastikan warning roc_auc kita ada di antara warning yang muncul
    pesan = [str(x.message) for x in w]
    ok_f = np.isnan(m["roc_auc"]) and any("roc_auc diisi NaN" in p for p in pesan) and np.isnan(m["specificity"])
    cek("f", "y_true satu kelas: roc_auc NaN + warning, tidak error", ok_f,
        f"roc_auc {m['roc_auc']}, specificity {m['specificity']}, {len(pesan)} warning: {pesan}")

    # g. summarize_folds pada 3 baris contoh
    contoh = pd.DataFrame({m_: [0.6, 0.8, 1.0] for m_ in METRIC_NAMES})
    contoh.loc[:, "roc_auc"] = [0.5, 0.7, np.nan]          # satu NaN dilewati
    s = summarize_folds(contoh)
    ok_g = (sama(s.loc["balanced_accuracy", "mean"], 0.8)
            and sama(s.loc["balanced_accuracy", "std"], np.std([0.6, 0.8, 1.0], ddof=1))   # = 0.2
            and sama(s.loc["roc_auc", "mean"], 0.6)
            and sama(s.loc["roc_auc", "std"], np.std([0.5, 0.7], ddof=1))
            and s.loc["balanced_accuracy", "n_fold"] == 3 and s.loc["roc_auc", "n_fold"] == 2
            and list(s.index) == METRIC_NAMES)
    cek("g", "summarize_folds: mean & std benar (std sampel, NaN dilewati)", ok_g,
        s.round(4).to_string())

    # h. Uji nyata: pipeline LOF + SMOTE + Ensemble pada satu split outer seed 42
    from sklearn.model_selection import StratifiedGroupKFold

    from src import config
    from src.data import load_clean_data
    from src.models import make_model
    from src.preprocessing import build_pipeline

    X, y, groups, _ = load_clean_data()
    outer = StratifiedGroupKFold(n_splits=config.N_OUTER_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    tr, te = next(outer.split(X, y, groups))
    pipe = build_pipeline(make_model("ens"), use_lof=True, use_smote=True).fit(X[tr], y[tr])
    proba1 = pipe.predict_proba(X[te])[:, list(pipe.classes_).index(1)]   # kolom kelas Parkinson
    m = compute_metrics(y[te], pipe.predict(X[te]), proba1)
    ok_h = (m["n_test"] == len(te) and m["tn"] + m["fp"] + m["fn"] + m["tp"] == len(te)
            and m["n_test_pd"] + m["n_test_sehat"] == len(te)
            and all(0 <= m[k] <= 1 for k in METRIC_NAMES if k != "mcc")
            and -1 <= m["mcc"] <= 1)                              # MCC bernilai -1..1
    cek("h", "Uji nyata LOF+SMOTE+Ensemble pada split outer seed 42", ok_h,
        f"test {m['n_test']} baris: Parkinson {m['n_test_pd']}, sehat {m['n_test_sehat']}\n"
        + "\n".join(f"{METRIC_LABELS[k]:22}: {m[k]:.4f}" for k in METRIC_NAMES)
        + f"\nTN {m['tn']}, FP {m['fp']}, FN {m['fn']}, TP {m['tp']}")

    # ----- Uji tambahan: MCC dan G-mean (arahan dosen 2026-10-20) -----
    # i. Hitung manual pada contoh uji c (TP=8, FN=2, TN=3, FP=1) dan tebak-Parkinson-semua
    m = compute_metrics(y_true, y_pred, proba)
    mcc_manual = (TP * TN - FP * FN) / np.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))   # 22/sqrt(1800)
    gmean_manual = np.sqrt((TP / (TP + FN)) * (TN / (TN + FP)))                              # sqrt(0.8 x 0.75)
    m_semua = compute_metrics(np.array([1] * 30 + [0] * 10), np.ones(40, dtype=int), np.full(40, 0.9))
    m_sempurna = compute_metrics(np.array([1] * 30 + [0] * 10), np.array([1] * 30 + [0] * 10),
                                 np.array([0.9] * 30 + [0.1] * 10))
    ok_i = (sama(m["mcc"], mcc_manual) and sama(m["g_mean"], gmean_manual)
            and sama(m["mcc"], matthews_corrcoef(y_true, y_pred))
            and m_semua["mcc"] == 0 and m_semua["g_mean"] == 0
            and m_sempurna["mcc"] == 1 and m_sempurna["g_mean"] == 1
            and METRIC_NAMES[:7] == METRIC_NAMES_LAMA and METRIC_NAMES[7:] == ["mcc", "g_mean"])
    cek("i", "MCC & G-mean cocok dengan hitungan manual; metrik lama tetap di urutan awal", ok_i,
        f"TP=8, FN=2, TN=3, FP=1 -> MCC fungsi {m['mcc']:.6f} | manual (8x3-1x2)/sqrt(9x10x4x5) = "
        f"{mcc_manual:.6f}\n"
        f"                         G-mean fungsi {m['g_mean']:.6f} | manual sqrt(0.8 x 0.75) = {gmean_manual:.6f}\n"
        f"Tebak Parkinson semua -> MCC {m_semua['mcc']}, G-mean {m_semua['g_mean']} | "
        f"sempurna -> MCC {m_sempurna['mcc']}, G-mean {m_sempurna['g_mean']}\n"
        f"METRIC_NAMES = {METRIC_NAMES}")

    # j. metrics_from_predictions == compute_metrics per (seed, fold), walau baris diacak
    rng = np.random.default_rng(7)
    potong = []
    for seed, fold in [(43, 2), (42, 1), (42, 2)]:
        yt = rng.integers(0, 2, 30)
        pr = np.clip(yt * 0.4 + rng.random(30) * 0.6, 0, 1)
        potong.append(pd.DataFrame({"seed": seed, "fold": fold, "y_true": yt,
                                    "y_pred": (pr >= 0.5).astype(int), "proba_pd": pr}))
    pred_contoh = pd.concat(potong, ignore_index=True).sample(frac=1, random_state=0)   # urutan diacak
    mp = metrics_from_predictions(pred_contoh)
    ok_j = list(zip(mp["seed"], mp["fold"])) == [(42, 1), (42, 2), (43, 2)]
    for _, r in mp.iterrows():
        p = pred_contoh[(pred_contoh.seed == r["seed"]) & (pred_contoh.fold == r["fold"])]
        ref = compute_metrics(p["y_true"], p["y_pred"], p["proba_pd"])
        ok_j &= all(sama(r[k], ref[k]) for k in ref)
    cek("j", "metrics_from_predictions: satu baris per (seed, fold), urut, sama dengan compute_metrics", ok_j,
        mp[["seed", "fold", "balanced_accuracy", "mcc", "g_mean", "tn", "fp", "fn", "tp"]].round(4).to_string(index=False))

    n_lulus = sum(hasil.values())
    print(f"\nHasil: {n_lulus}/{len(hasil)} uji LULUS")
    return n_lulus == len(hasil)


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run_tests() else 1)
