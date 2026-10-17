"""
pipeline.py
===========
Outer loop: menjalankan satu skenario dari awal sampai akhir (Repeated Nested Stratified Group CV).
Langkah flowchart: OUTER SPLIT (repeat 10x, StratifiedGroupKFold k=5 per subjek) -> OUTER TRAIN / OUTER TEST
-> TUNING (inner loop, src/tuning.py) -> MODEL FINAL di outer train -> PREDICT OUTER TEST -> METRIK PER FOLD

Gambaran sederhana:
    ulangi 10 kali (seed 42..51):
        bagi 32 orang jadi 5 kelompok (per orang)       <- outer split
        untuk tiap kelompok:
            outer test  = 1 kelompok (dikunci)
            outer train = 4 kelompok lain
            tune() hanya di outer train                 <- inner loop (langkah 7)
            latih model final di seluruh outer train
            prediksi outer test, hitung metrik          <- langkah 6
    simpan 50 baris hasil (satu baris per outer fold)

Isi:
    1. make_outer_cv(seed)        -> pembagi outer fold (per subjek)
    2. run_fold(...)              -> satu outer fold: tune -> fit final -> predict -> metrik
    3. Simpan file dengan aman    -> _write_atomic (tulis ke file sementara, lalu ganti nama)
    4. run_scenario(...)          -> semua ulangan x fold untuk satu skenario, simpan tiap fold
    5. load_results(...)          -> baca per_fold.csv (dipakai notebook 03)
    6. Uji otomatis               -> jalankan: python -m src.pipeline (menulis ke folder sementara)
"""

import json
import os
import platform
import time
from datetime import datetime

import numpy as np
import pandas as pd

from src import config
from src.data import load_clean_data
from src.evaluation import compute_metrics
from src.preprocessing import resampling_summary
from src.tuning import make_final_pipeline, tune
from sklearn.model_selection import StratifiedGroupKFold


# =====================================================================
# 1. OUTER SPLIT
# =====================================================================
def make_outer_cv(seed):
    """Buat pembagi outer fold.

    Langkah flowchart: OUTER SPLIT (StratifiedGroupKFold k=5 per subjek).

    Masukan : seed -> seed ulangan (42..51). Semua skenario memakai seed yang sama -> fold identik (berpasangan).
    Keluaran: StratifiedGroupKFold(n_splits=config.N_OUTER_FOLDS, shuffle=True, random_state=seed)
    """
    return StratifiedGroupKFold(n_splits=config.N_OUTER_FOLDS, shuffle=True, random_state=seed)


# =====================================================================
# 2. SATU OUTER FOLD
# =====================================================================
def run_fold(X, y, groups, train_idx, test_idx, model_type, use_lof, use_smote, seed, class_weight=None):
    """Jalankan satu outer fold.

    Langkah flowchart: OUTER TRAIN/TEST -> TUNING -> MODEL FINAL -> PREDICT OUTER TEST -> METRIK PER FOLD.

    Masukan :
        X, y, groups         -> seluruh data (195 baris)
        train_idx, test_idx  -> indeks outer train dan outer test
        model_type, use_lof, use_smote, class_weight -> pengaturan skenario
        seed                 -> seed ulangan (dipakai juga untuk inner fold)
    Keluaran: (baris, prediksi)
        baris    -> dict hasil fold: subjek test, metrik, inner_best_score, best_params (JSON),
                    ringkasan LOF/SMOTE, n_kandidat_total, waktu_detik
        prediksi -> DataFrame per rekaman test: index_baris, subject, y_true, y_pred, proba_pd
    """
    t0 = time.perf_counter()
    X_tr, y_tr, g_tr = X[train_idx], y[train_idx], groups[train_idx]
    X_te, y_te, g_te = X[test_idx], y[test_idx], groups[test_idx]

    # Satu subjek tidak boleh ada di outer train dan outer test sekaligus
    bocor = set(g_tr) & set(g_te)
    assert not bocor, f"Subjek bocor antara outer train dan outer test: {sorted(bocor)}"

    # Inner loop: cari hyperparameter terbaik HANYA dari outer train
    hasil = tune(X_tr, y_tr, g_tr, model_type, use_lof, use_smote, seed=seed, class_weight=class_weight)

    # Model final: dilatih ulang di seluruh outer train dengan hyperparameter terbaik
    final = make_final_pipeline(model_type, use_lof, use_smote, hasil["best_params"],
                                class_weight=class_weight).fit(X_tr, y_tr)

    # Prediksi outer test (data test hanya di-transform scaler, tidak kena LOF/SMOTE)
    kolom_pd = list(final.classes_).index(1)
    proba = final.predict_proba(X_te)[:, kolom_pd]
    pred = final.predict(X_te)

    metrik = compute_metrics(y_te, pred, proba)
    subjek_test = sorted(set(g_te))
    baris = {
        "test_subjects": ";".join(subjek_test),
        "n_train_subjects": len(set(g_tr)),
        "n_test_subjects": len(subjek_test),
        "n_test_subjects_sehat": len(set(g_te[y_te == 0])),
        **metrik,
        "inner_best_score": hasil["best_score"],
        "best_params": json.dumps(hasil["best_params"], sort_keys=True),
        **resampling_summary(final, y_tr),
        "n_kandidat_total": hasil["n_kandidat_total"],
        "waktu_detik": round(time.perf_counter() - t0, 3),
    }
    prediksi = pd.DataFrame({
        "index_baris": test_idx,
        "subject": g_te,
        "y_true": y_te,
        "y_pred": pred,
        "proba_pd": proba,
    })
    return baris, prediksi


# =====================================================================
# 3. SIMPAN FILE DENGAN AMAN
# =====================================================================
def _write_atomic(path, tulis):
    """Tulis file lewat file sementara lalu ganti nama, supaya file tidak pernah setengah jadi.

    Langkah flowchart: pendukung penyimpanan hasil.

    Masukan : path -> file tujuan; tulis -> fungsi yang menulis ke path sementara, mis. lambda p: df.to_csv(p)
    Keluaran: tidak ada. Mengulang beberapa kali jika file sedang dikunci (mis. OneDrive sedang sinkronisasi).
    """
    tmp = path.with_name(path.name + ".tmp")
    tulis(tmp)
    for percobaan in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if percobaan == 19:
                raise
            time.sleep(0.5)


# =====================================================================
# 4. SATU SKENARIO (REPEAT x OUTER FOLD)
# =====================================================================
def run_scenario(scenario_name, n_repeats=None, results_dir=None, resume=True, verbose=True):
    """Jalankan satu skenario: n_repeats ulangan x 5 outer fold.

    Langkah flowchart: OUTER SPLIT (repeat 10x) -> ... -> METRIK PER FOLD -> simpan hasil.

    Masukan :
        scenario_name -> kunci di config.SCENARIOS, mis. "S07_LOF_SMOTE_Ensemble"
        n_repeats     -> jumlah ulangan (default config.N_REPEATS = 10); seed = config.REPEAT_SEEDS[:n_repeats]
        results_dir   -> folder hasil (default experiments/<scenario_name>/results)
        resume        -> True = lewati (seed, fold) yang sudah ada di per_fold.csv
        verbose       -> True = cetak progres per fold
    Keluaran: DataFrame per_fold (satu baris = satu outer fold).
    File    : per_fold.csv dan predictions.csv (ditulis ulang setiap 1 fold selesai), metadata.json.
              Urutan tulis: predictions.csv dulu, lalu per_fold.csv. Satu fold dianggap selesai
              jika sudah ada di per_fold.csv; prediksi fold yang belum tercatat dibuang saat resume.
    """
    if scenario_name not in config.SCENARIOS:
        raise KeyError(f"Skenario {scenario_name!r} tidak ada di config.SCENARIOS.")
    s = config.SCENARIOS[scenario_name]
    model_type, use_lof, use_smote = s["model"], s["use_lof"], s["use_smote"]
    class_weight = s.get("class_weight")

    n_repeats = config.N_REPEATS if n_repeats is None else n_repeats
    seeds = config.REPEAT_SEEDS[:n_repeats]
    results_dir = (config.EXPERIMENTS_DIR / scenario_name / "results") if results_dir is None else results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    f_fold, f_pred, f_meta = (results_dir / "per_fold.csv", results_dir / "predictions.csv",
                              results_dir / "metadata.json")

    # --- Muat hasil lama (resume) ---
    per_fold, predictions = pd.DataFrame(), pd.DataFrame()
    if resume and f_fold.exists():
        per_fold = pd.read_csv(f_fold, float_precision="round_trip")
        assert (per_fold["scenario"] == scenario_name).all(), f"{f_fold} berisi skenario lain."
    selesai = set(zip(per_fold["seed"], per_fold["fold"])) if len(per_fold) else set()
    if resume and f_pred.exists() and selesai:
        predictions = pd.read_csv(f_pred, float_precision="round_trip")
        tercatat = [(sd, fd) in selesai for sd, fd in zip(predictions["seed"], predictions["fold"])]
        predictions = predictions[tercatat]          # buang prediksi fold yang belum tercatat di per_fold

    # --- Metadata awal ---
    mulai, t_mulai = datetime.now(), time.perf_counter()
    import imblearn
    import sklearn
    metadata = {
        "scenario": scenario_name,
        "pengaturan": {"model": model_type, "use_lof": use_lof, "use_smote": use_smote,
                       "class_weight": class_weight},
        "seeds": seeds, "n_repeats": n_repeats,
        "n_outer_folds": config.N_OUTER_FOLDS, "n_inner_folds": config.N_INNER_FOLDS,
        "scoring": config.SCORING,
        "versi": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                  "imblearn": imblearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "waktu_mulai": mulai.isoformat(timespec="seconds"), "waktu_selesai": None, "total_detik": None,
        "n_fold_dihitung": 0, "n_fold_dilewati": 0,
    }

    def simpan_metadata():
        _write_atomic(f_meta, lambda p: p.write_text(json.dumps(metadata, indent=2, ensure_ascii=False),
                                                     encoding="utf-8"))

    simpan_metadata()

    # --- Loop ulangan x outer fold ---
    X, y, groups, _ = load_clean_data()
    for repeat, seed in enumerate(seeds):
        for fold, (tr, te) in enumerate(make_outer_cv(seed).split(X, y, groups), start=1):
            label = f"[{scenario_name}] repeat {repeat} (seed {seed}) fold {fold}/{config.N_OUTER_FOLDS}"
            if (seed, fold) in selesai:
                metadata["n_fold_dilewati"] += 1
                if verbose:
                    print(f"{label}: sudah ada, dilewati")
                continue

            baris, prediksi = run_fold(X, y, groups, tr, te, model_type, use_lof, use_smote, seed, class_weight)
            kunci = {"scenario": scenario_name, "repeat": repeat, "seed": seed, "fold": fold}

            prediksi = pd.concat([pd.DataFrame([kunci] * len(prediksi)), prediksi], axis=1)
            predictions = pd.concat([d for d in (predictions, prediksi) if len(d)], ignore_index=True)
            predictions = predictions.sort_values(["seed", "fold", "index_baris"], ignore_index=True)
            per_fold = pd.concat([d for d in (per_fold, pd.DataFrame([{**kunci, **baris}])) if len(d)],
                                 ignore_index=True)
            per_fold = per_fold.sort_values(["seed", "fold"], ignore_index=True)

            # Simpan setiap selesai 1 fold: prediksi dulu, lalu per_fold (penanda fold selesai)
            _write_atomic(f_pred, lambda p: predictions.to_csv(p, index=False))
            _write_atomic(f_fold, lambda p: per_fold.to_csv(p, index=False))
            selesai.add((seed, fold))
            metadata["n_fold_dihitung"] += 1
            if verbose:
                print(f"{label}: bal.acc {baris['balanced_accuracy']:.4f} | {baris['waktu_detik']:.1f} dtk",
                      flush=True)

    # --- Metadata akhir ---
    metadata["waktu_selesai"] = datetime.now().isoformat(timespec="seconds")
    metadata["total_detik"] = round(time.perf_counter() - t_mulai, 3)
    metadata["n_fold_di_file"] = len(per_fold)
    simpan_metadata()
    if verbose:
        print(f"[{scenario_name}] selesai: {metadata['n_fold_dihitung']} fold dihitung, "
              f"{metadata['n_fold_dilewati']} dilewati, {metadata['total_detik']:.1f} dtk -> {results_dir}")
    return per_fold


# =====================================================================
# 5. MEMBACA HASIL
# =====================================================================
def load_results(scenario_name, results_dir=None):
    """Baca per_fold.csv satu skenario.

    Langkah flowchart: pendukung notebook 03 (perbandingan & uji statistik).

    Masukan : scenario_name, results_dir (default experiments/<scenario_name>/results)
    Keluaran: DataFrame per_fold (urut seed, fold)
    """
    results_dir = (config.EXPERIMENTS_DIR / scenario_name / "results") if results_dir is None else results_dir
    per_fold = pd.read_csv(results_dir / "per_fold.csv", float_precision="round_trip")
    return per_fold.sort_values(["seed", "fold"], ignore_index=True)


# =====================================================================
# 6. UJI OTOMATIS (jalankan: python -m src.pipeline)
# =====================================================================
def _run_tests():
    """Uji a-g untuk outer loop. Semua hasil ditulis ke folder sementara, BUKAN experiments/.

    Masukan : tidak ada.
    Keluaran: True jika semua uji LULUS. Hasil tiap uji dicetak ke layar.
    """
    import tempfile
    from collections import Counter
    from pathlib import Path

    from src.evaluation import METRIC_NAMES, summarize_folds

    hasil = {}

    def cek(kode, nama, lulus, detail=""):
        hasil[kode] = bool(lulus)
        print(f"[{'LULUS' if lulus else 'GAGAL'}] {kode}. {nama}")
        if detail:
            print("        " + detail.replace("\n", "\n        "))

    KOLOM_WAJIB = (["scenario", "repeat", "seed", "fold", "test_subjects", "n_train_subjects", "n_test_subjects"]
                   + METRIC_NAMES + ["tn", "fp", "fn", "tp", "n_test", "n_test_pd", "n_test_sehat",
                                     "inner_best_score", "best_params", "train_sehat", "train_pd", "lof_dibuang",
                                     "lof_sehat", "lof_pd", "smote_k", "smote_sintetis", "akhir_sehat",
                                     "akhir_pd", "n_kandidat_total", "waktu_detik"])
    KOLOM_HASIL = METRIC_NAMES + ["tn", "fp", "fn", "tp", "inner_best_score", "best_params", "test_subjects"]

    X, y, groups, _ = load_clean_data()
    seed0 = config.REPEAT_SEEDS[0]

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp = Path(tmp)
        print(f"Folder sementara untuk uji: {tmp}\n")

        # a. S01, 1 ulangan
        t0 = time.perf_counter()
        da = run_scenario("S01_SVM", n_repeats=1, results_dir=tmp / "a", verbose=True)
        ta = time.perf_counter() - t0
        kolom_hilang = [k for k in KOLOM_WAJIB if k not in da.columns]
        hitung = Counter(sub for t in da["test_subjects"] for sub in t.split(";"))
        bocor = []
        for fold, (tr, te) in enumerate(make_outer_cv(seed0).split(X, y, groups), start=1):
            uji = set(da.loc[da["fold"] == fold, "test_subjects"].iloc[0].split(";"))
            if uji != set(groups[te]) or uji & set(groups[tr]):
                bocor.append(fold)
        ok_a = (len(da) == 5 and not kolom_hilang and set(hitung) == set(groups)
                and set(hitung.values()) == {1} and not bocor
                and (da["n_train_subjects"] + da["n_test_subjects"] == 32).all())
        cek("a", "S01 1 ulangan: 5 baris, kolom lengkap, tiap subjek tepat 1x jadi test, tidak bocor", ok_a,
            f"baris {len(da)}, kolom hilang {kolom_hilang}, subjek sebagai test {len(hitung)} "
            f"(frekuensi {sorted(set(hitung.values()))}), fold bocor {bocor}, waktu {ta:.1f} dtk\n"
            + da[["fold", "n_train_subjects", "n_test_subjects", "n_test_subjects_sehat",
                  "test_subjects"]].to_string(index=False))

        # b. predictions.csv 195 baris dan cocok dengan confusion matrix
        pa = pd.read_csv(tmp / "a" / "predictions.csv")
        cocok = []
        for _, r in da.iterrows():
            p = pa[(pa["seed"] == r["seed"]) & (pa["fold"] == r["fold"])]
            cm = (int(((p.y_true == 0) & (p.y_pred == 0)).sum()), int(((p.y_true == 0) & (p.y_pred == 1)).sum()),
                  int(((p.y_true == 1) & (p.y_pred == 0)).sum()), int(((p.y_true == 1) & (p.y_pred == 1)).sum()))
            cocok.append(cm == (r["tn"], r["fp"], r["fn"], r["tp"]))
        ok_b = (len(pa) == 195 and sorted(pa["index_baris"]) == list(range(195)) and all(cocok)
                and (pa["y_true"].to_numpy() == y[pa["index_baris"]]).all())
        cek("b", "predictions.csv 1 ulangan: 195 baris, tiap rekaman sekali, cocok dengan TN/FP/FN/TP", ok_b,
            f"baris {len(pa)}, index unik {pa['index_baris'].nunique()}, cocok per fold {cocok}")

        # c. Fold berpasangan S01 vs S02
        dc = run_scenario("S02_KNN", n_repeats=1, results_dir=tmp / "c", verbose=False)
        kiri = da.set_index(["seed", "fold"])["test_subjects"]
        kanan = dc.set_index(["seed", "fold"])["test_subjects"]
        cek("c", "Fold berpasangan: test_subjects S01 == S02 per (seed, fold)", kiri.equals(kanan),
            f"{int((kiri == kanan).sum())}/{len(kiri)} fold identik")

        # d. Reproducible: S01 dua kali di folder berbeda
        dd = run_scenario("S01_SVM", n_repeats=1, results_dir=tmp / "d", verbose=False)
        ok_d = da[KOLOM_HASIL].equals(dd[KOLOM_HASIL])
        cek("d", "Reproducible: S01 dua kali (folder berbeda) -> metrik identik", ok_d,
            f"bal.acc run 1 {da['balanced_accuracy'].round(4).tolist()}\n"
            f"bal.acc run 2 {dd['balanced_accuracy'].round(4).tolist()}")

        # e. Resume
        fa = {n: (tmp / "a" / n).read_bytes() for n in ("per_fold.csv", "predictions.csv")}
        t0 = time.perf_counter()
        de1 = run_scenario("S01_SVM", n_repeats=1, results_dir=tmp / "a", verbose=False)
        te1 = time.perf_counter() - t0
        meta1 = json.loads((tmp / "a" / "metadata.json").read_text(encoding="utf-8"))
        tidak_berubah = all((tmp / "a" / n).read_bytes() == b for n, b in fa.items())

        pf = pd.read_csv(tmp / "a" / "per_fold.csv", float_precision="round_trip")
        pf.iloc[:-2].to_csv(tmp / "a" / "per_fold.csv", index=False)        # hapus 2 baris terakhir
        de2 = run_scenario("S01_SVM", n_repeats=1, results_dir=tmp / "a", verbose=True)
        meta2 = json.loads((tmp / "a" / "metadata.json").read_text(encoding="utf-8"))
        pe = pd.read_csv(tmp / "a" / "predictions.csv")
        ok_e = (meta1["n_fold_dihitung"] == 0 and meta1["n_fold_dilewati"] == 5 and tidak_berubah
                and len(de1) == 5
                and meta2["n_fold_dihitung"] == 2 and meta2["n_fold_dilewati"] == 3
                and len(de2) == 5 and len(pe) == 195 and pe["index_baris"].is_unique
                and da[KOLOM_HASIL].equals(de2[KOLOM_HASIL]))
        cek("e", "Resume: tidak menghitung ulang; setelah 2 baris dihapus hanya 2 fold dihitung ulang", ok_e,
            f"run ulang: dihitung {meta1['n_fold_dihitung']}, dilewati {meta1['n_fold_dilewati']}, "
            f"{te1:.1f} dtk, file tidak berubah? {tidak_berubah}\n"
            f"setelah hapus 2 baris: dihitung {meta2['n_fold_dihitung']}, dilewati {meta2['n_fold_dilewati']}, "
            f"per_fold {len(de2)} baris, predictions {len(pe)} baris (index unik {pe['index_baris'].is_unique}), "
            f"hasil sama dengan awal? {da[KOLOM_HASIL].equals(de2[KOLOM_HASIL])}")

        # f. metadata.json
        cek("f", "metadata.json ada dan berisi sklearn 1.9.1", meta2["versi"]["sklearn"] == "1.9.1",
            f"versi {meta2['versi']} | seeds {meta2['seeds']} | mulai {meta2['waktu_mulai']}, "
            f"selesai {meta2['waktu_selesai']}")

        # g. SMOKE TEST S07, 1 ulangan
        t0 = time.perf_counter()
        dg = run_scenario("S07_LOF_SMOTE_Ensemble", n_repeats=1, results_dir=tmp / "g", verbose=True)
        tg = time.perf_counter() - t0
        tabel = dg[["repeat", "fold", "balanced_accuracy", "recall", "specificity", "roc_auc",
                    "n_test_subjects_sehat", "n_test_sehat", "inner_best_score", "waktu_detik"]].copy()
        tabel["bobot (svm, knn)"] = [json.loads(b)["clf__weights"] for b in dg["best_params"]]
        ringkas = summarize_folds(dg)
        cek("g", "SMOKE TEST S07 1 ulangan berjalan (5 fold)", len(dg) == 5 and dg[METRIC_NAMES[0]].notna().all(),
            tabel.round(4).to_string(index=False) + "\n\n" + ringkas.round(4).to_string()
            + f"\n\nWaktu S07 1 ulangan: {tg:.1f} dtk -> perkiraan 10 ulangan: ~{tg * 10 / 60:.1f} menit")

    n_lulus = sum(hasil.values())
    print(f"\nHasil: {n_lulus}/{len(hasil)} uji LULUS")
    return n_lulus == len(hasil)


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run_tests() else 1)
