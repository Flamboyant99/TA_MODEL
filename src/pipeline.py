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
    6. update_metrics(...)        -> tambah kolom metrik baru (mcc, g_mean) ke hasil lama dari predictions.csv
    7. Uji otomatis               -> jalankan: python -m src.pipeline (menulis ke folder sementara)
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
from src.evaluation import METRIC_NAMES_BARU, METRIC_NAMES_LAMA, compute_metrics, metrics_from_predictions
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
def run_fold(X, y, groups, train_idx, test_idx, model_type, use_lof, use_smote, seed, class_weight=None,
             urutan=config.DEFAULT_URUTAN):
    """Jalankan satu outer fold.

    Langkah flowchart: OUTER TRAIN/TEST -> TUNING -> MODEL FINAL -> PREDICT OUTER TEST -> METRIK PER FOLD.

    Masukan :
        X, y, groups         -> seluruh data (195 baris)
        train_idx, test_idx  -> indeks outer train dan outer test
        model_type, use_lof, use_smote, class_weight, urutan -> pengaturan skenario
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
    hasil = tune(X_tr, y_tr, g_tr, model_type, use_lof, use_smote, seed=seed, class_weight=class_weight,
                 urutan=urutan)

    # Model final: dilatih ulang di seluruh outer train dengan hyperparameter terbaik
    final = make_final_pipeline(model_type, use_lof, use_smote, hasil["best_params"],
                                class_weight=class_weight, urutan=urutan).fit(X_tr, y_tr)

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
              Jika semua fold sudah ada, tidak ada file yang ditulis (metadata.json run asli tetap utuh).
    """
    if scenario_name not in config.SCENARIOS:
        raise KeyError(f"Skenario {scenario_name!r} tidak ada di config.SCENARIOS.")
    s = config.SCENARIOS[scenario_name]
    model_type, use_lof, use_smote = s["model"], s["use_lof"], s["use_smote"]
    class_weight = s.get("class_weight")
    urutan = s.get("urutan", config.DEFAULT_URUTAN)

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

    # --- Rencana: semua (ulangan, fold); yang sudah ada di per_fold.csv dilewati ---
    X, y, groups, _ = load_clean_data()
    rencana = [(repeat, seed, fold, tr, te) for repeat, seed in enumerate(seeds)
               for fold, (tr, te) in enumerate(make_outer_cv(seed).split(X, y, groups), start=1)]
    if f_meta.exists() and all((seed, fold) in selesai for _, seed, fold, _, _ in rencana):
        if verbose:
            print(f"[{scenario_name}] semua {len(rencana)} fold sudah ada di {f_fold.name}: tidak ada yang "
                  f"dihitung, file hasil (termasuk metadata.json) tidak diubah -> {results_dir}")
        return per_fold

    # --- Metadata awal ---
    mulai, t_mulai = datetime.now(), time.perf_counter()
    import imblearn
    import sklearn
    metadata = {
        "scenario": scenario_name,
        "pengaturan": {"model": model_type, "use_lof": use_lof, "use_smote": use_smote,
                       "class_weight": class_weight, "urutan": urutan},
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
    for repeat, seed, fold, tr, te in rencana:
        label = f"[{scenario_name}] repeat {repeat} (seed {seed}) fold {fold}/{config.N_OUTER_FOLDS}"
        if (seed, fold) in selesai:
            metadata["n_fold_dilewati"] += 1
            if verbose:
                print(f"{label}: sudah ada, dilewati")
            continue

        baris, prediksi = run_fold(X, y, groups, tr, te, model_type, use_lof, use_smote, seed, class_weight,
                                   urutan=urutan)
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
# 6. TAMBAH METRIK BARU KE HASIL LAMA (tanpa melatih ulang)
# =====================================================================
def update_metrics(scenario_name, results_dir=None, verbose=True):
    """Tambahkan kolom mcc dan g_mean ke per_fold.csv yang sudah ada, dihitung dari predictions.csv.

    Langkah flowchart: METRIK PER FOLD (arahan dosen 2026-10-20: metrik tambahan MCC dan G-mean).

    Masukan : scenario_name, results_dir (default experiments/<scenario_name>/results), verbose
    Keluaran: dict laporan {"scenario", "n_fold", "selisih_maks", "ditulis"}
    Proses  :
        1. Hitung ulang metrik tiap (seed, fold) dari predictions.csv.
        2. ASSERT metrik lama + tn/fp/fn/tp/n_test identik dengan per_fold.csv (atol 1e-12, NaN = NaN).
           Kalau tidak identik -> berhenti dengan error, file tidak disentuh.
        3. Sisipkan HANYA kolom mcc dan g_mean tepat setelah roc_auc. Kolom lain dipertahankan
           sebagai teks aslinya, urutan baris tidak berubah. Ditulis atomik dan dicek ulang.
        4. Idempoten: kalau mcc dan g_mean sudah ada dan nilainya sama -> tidak menulis apa pun.
    """
    results_dir = (config.EXPERIMENTS_DIR / scenario_name / "results") if results_dir is None else results_dir
    f_fold, f_pred = results_dir / "per_fold.csv", results_dir / "predictions.csv"
    teks = pd.read_csv(f_fold, dtype=str, keep_default_na=False)          # isi asli persis (sebagai teks)
    pf = pd.read_csv(f_fold, float_precision="round_trip")
    hitung = metrics_from_predictions(pd.read_csv(f_pred, float_precision="round_trip"))

    # 1-2. Cocokkan metrik lama
    assert set(zip(hitung["seed"], hitung["fold"])) == set(zip(pf["seed"], pf["fold"])), \
        f"{scenario_name}: pasangan (seed, fold) di predictions.csv dan per_fold.csv berbeda"
    gabung = pf[["seed", "fold"]].merge(hitung, on=["seed", "fold"], how="left", validate="one_to_one")
    selisih_maks = 0.0
    for k in METRIC_NAMES_LAMA + ["tn", "fp", "fn", "tp", "n_test", "n_test_pd", "n_test_sehat"]:
        lama, baru = pf[k].to_numpy(dtype=float), gabung[k].to_numpy(dtype=float)
        assert np.allclose(lama, baru, rtol=0, atol=1e-12, equal_nan=True), \
            f"{scenario_name}: kolom {k} hasil hitung ulang TIDAK sama dengan per_fold.csv"
        beda = np.abs(lama - baru)[~(np.isnan(lama) & np.isnan(baru))]
        selisih_maks = max(selisih_maks, float(beda.max()) if len(beda) else 0.0)

    laporan = {"scenario": scenario_name, "n_fold": len(pf), "selisih_maks": selisih_maks, "ditulis": False}

    # 4. Idempoten
    if all(k in pf.columns for k in METRIC_NAMES_BARU):
        for k in METRIC_NAMES_BARU:
            assert np.allclose(pf[k].to_numpy(dtype=float), gabung[k].to_numpy(dtype=float),
                               rtol=0, atol=1e-12, equal_nan=True), f"{scenario_name}: kolom {k} lama berbeda"
        if verbose:
            print(f"[{scenario_name}] cek metrik lama LULUS (selisih maks {selisih_maks:.1e}); "
                  f"{METRIC_NAMES_BARU} sudah ada dan sama -> tidak ditulis")
        return laporan

    # 3. Sisipkan kolom baru setelah roc_auc, kolom lain tetap teks asli
    kolom_lama = [c for c in teks.columns if c not in METRIC_NAMES_BARU]
    keluaran = teks[kolom_lama].copy()
    posisi = keluaran.columns.get_loc("roc_auc") + 1
    for i, k in enumerate(METRIC_NAMES_BARU):
        keluaran.insert(posisi + i, k, gabung[k].to_numpy(dtype=float))

    def tulis(p):
        keluaran.to_csv(p, index=False)
        cek_teks = pd.read_csv(p, dtype=str, keep_default_na=False)
        cek_angka = pd.read_csv(p, float_precision="round_trip")
        ok = (cek_teks[kolom_lama].equals(teks[kolom_lama])
              and all(np.allclose(cek_angka[k], gabung[k], rtol=0, atol=0, equal_nan=True)
                      for k in METRIC_NAMES_BARU))
        if not ok:
            p.unlink()
            raise AssertionError(f"{scenario_name}: hasil tulis ulang tidak sesuai, file asli tidak diubah")

    _write_atomic(f_fold, tulis)
    laporan["ditulis"] = True
    if verbose:
        print(f"[{scenario_name}] cek metrik lama LULUS (selisih maks {selisih_maks:.1e}); "
              f"kolom {METRIC_NAMES_BARU} ditambahkan setelah roc_auc -> {f_fold}")
    return laporan


# =====================================================================
# 7. UJI OTOMATIS (jalankan: python -m src.pipeline)
# =====================================================================
def _run_tests():
    """Uji a-j untuk outer loop. Semua hasil ditulis ke folder sementara; experiments/ hanya DIBACA (uji h, j).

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

        # e. Resume. Run ulang tanpa fold baru tidak menulis file apa pun (termasuk metadata.json),
        #    jadi ketiga file dicek byte per byte.
        fa = {n: (tmp / "a" / n).read_bytes() for n in ("per_fold.csv", "predictions.csv", "metadata.json")}
        t0 = time.perf_counter()
        de1 = run_scenario("S01_SVM", n_repeats=1, results_dir=tmp / "a", verbose=True)
        te1 = time.perf_counter() - t0
        tidak_berubah = all((tmp / "a" / n).read_bytes() == b for n, b in fa.items())

        pf = pd.read_csv(tmp / "a" / "per_fold.csv", float_precision="round_trip")
        pf.iloc[:-2].to_csv(tmp / "a" / "per_fold.csv", index=False)        # hapus 2 baris terakhir
        de2 = run_scenario("S01_SVM", n_repeats=1, results_dir=tmp / "a", verbose=True)
        meta2 = json.loads((tmp / "a" / "metadata.json").read_text(encoding="utf-8"))
        pe = pd.read_csv(tmp / "a" / "predictions.csv")
        ok_e = (tidak_berubah and len(de1) == 5 and te1 < 5
                and meta2["n_fold_dihitung"] == 2 and meta2["n_fold_dilewati"] == 3
                and len(de2) == 5 and len(pe) == 195 and pe["index_baris"].is_unique
                and da[KOLOM_HASIL].equals(de2[KOLOM_HASIL]))
        cek("e", "Resume: tidak menghitung ulang; setelah 2 baris dihapus hanya 2 fold dihitung ulang", ok_e,
            f"run ulang: {len(de1)} baris dikembalikan, {te1:.1f} dtk, per_fold/predictions/metadata "
            f"tidak berubah (byte)? {tidak_berubah}\n"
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

        # ----- Uji tambahan (arahan dosen 2026-10-20) -----
        # h. KOMPATIBILITAS: S07 seed 42 fold 1 dengan kode baru == hasil tersimpan (HANYA membaca experiments/)
        asli_dir = config.EXPERIMENTS_DIR / "S07_LOF_SMOTE_Ensemble" / "results"
        asli = pd.read_csv(asli_dir / "per_fold.csv", float_precision="round_trip")
        asli = asli[(asli["seed"] == seed0) & (asli["fold"] == 1)].iloc[0]
        asli_pred = pd.read_csv(asli_dir / "predictions.csv", float_precision="round_trip")
        asli_pred = asli_pred[(asli_pred["seed"] == seed0) & (asli_pred["fold"] == 1)]
        tr, te = next(make_outer_cv(seed0).split(X, y, groups))
        s07 = config.SCENARIOS["S07_LOF_SMOTE_Ensemble"]
        t0 = time.perf_counter()
        bh, ph = run_fold(X, y, groups, tr, te, s07["model"], s07["use_lof"], s07["use_smote"], seed0,
                          s07.get("class_weight"), urutan=s07.get("urutan", config.DEFAULT_URUTAN))
        th = time.perf_counter() - t0
        beda = [k for k in METRIC_NAMES_LAMA + ["tn", "fp", "fn", "tp", "inner_best_score"]
                if not np.isclose(bh[k], asli[k], rtol=0, atol=1e-12, equal_nan=True)]
        ok_h = (not beda and bh["best_params"] == asli["best_params"] and bh["test_subjects"] == asli["test_subjects"]
                and np.array_equal(ph["y_pred"].to_numpy(), asli_pred["y_pred"].to_numpy())
                and np.allclose(ph["proba_pd"].to_numpy(), asli_pred["proba_pd"].to_numpy(), rtol=0, atol=1e-12))
        cek("h", "KOMPATIBILITAS: S07 seed 42 fold 1 kode baru == per_fold.csv & predictions.csv tersimpan", ok_h,
            f"kolom berbeda: {beda} | best_params sama? {bh['best_params'] == asli['best_params']}\n"
            f"bal.acc baru {bh['balanced_accuracy']:.10f} | tersimpan {asli['balanced_accuracy']:.10f}\n"
            f"inner_best_score baru {bh['inner_best_score']:.10f} | tersimpan {asli['inner_best_score']:.10f}\n"
            f"prediksi per rekaman ({len(ph)}) identik? {np.array_equal(ph['y_pred'], asli_pred['y_pred'])} | "
            f"waktu {th:.1f} dtk\nbest_params: {bh['best_params']}")

        # i. Skenario baru S13 (SMOTE -> LOF), 1 ulangan, di folder sementara
        t0 = time.perf_counter()
        di = run_scenario("S13_SMOTE_LOF_SVM", n_repeats=1, results_dir=tmp / "i", verbose=False)
        ti = time.perf_counter() - t0
        meta_i = json.loads((tmp / "i" / "metadata.json").read_text(encoding="utf-8"))
        total = lambda d, pre: d[f"{pre}_sehat"] + d[f"{pre}_pd"]   # noqa: E731
        ok_i = (len(di) == 5 and (di["urutan"] == "smote_lof").all()
                and (di["lof_dibuang_sintetis"] <= di["smote_sintetis"]).all()
                and (total(di, "akhir") == total(di, "train") + di["smote_sintetis"] - di["lof_dibuang"]).all()
                and meta_i["pengaturan"]["urutan"] == "smote_lof"
                and all(k in di.columns for k in METRIC_NAMES))
        cek("i", "S13 (SMOTE -> LOF) 1 ulangan: urutan tercatat, sintetis dibuang <= sintetis, jumlah baris konsisten",
            ok_i, di[["fold", "balanced_accuracy", "mcc", "g_mean", "train_sehat", "train_pd", "smote_sintetis",
                      "lof_dibuang", "lof_dibuang_sintetis", "akhir_sehat", "akhir_pd", "urutan"]].round(4)
            .to_string(index=False) + f"\nmetadata pengaturan: {meta_i['pengaturan']} | waktu {ti:.1f} dtk")

        # j. update_metrics pada SALINAN hasil S01 (experiments/ hanya dibaca)
        import shutil
        dj = tmp / "j"
        dj.mkdir()
        for n in ("per_fold.csv", "predictions.csv"):
            shutil.copy(config.EXPERIMENTS_DIR / "S01_SVM" / "results" / n, dj / n)
        sebelum_teks = pd.read_csv(dj / "per_fold.csv", dtype=str, keep_default_na=False)
        if all(k in sebelum_teks.columns for k in METRIC_NAMES_BARU):        # bila S01 asli sudah diperbarui
            sebelum_teks = sebelum_teks.drop(columns=METRIC_NAMES_BARU)
            sebelum_teks.to_csv(dj / "per_fold.csv", index=False)
        lap1 = update_metrics("S01_SVM", results_dir=dj, verbose=False)
        sesudah_teks = pd.read_csv(dj / "per_fold.csv", dtype=str, keep_default_na=False)
        byte1 = (dj / "per_fold.csv").read_bytes()
        lap2 = update_metrics("S01_SVM", results_dir=dj, verbose=False)          # kedua kali: idempoten
        idempoten = (dj / "per_fold.csv").read_bytes() == byte1 and not lap2["ditulis"]
        kolom_baru = [c for c in sesudah_teks.columns if c not in sebelum_teks.columns]
        posisi = list(sesudah_teks.columns).index("roc_auc")
        # Uji negatif: metrik lama yang diubah harus memicu error dan file tidak disentuh
        rusak = pd.read_csv(dj / "per_fold.csv", float_precision="round_trip").drop(columns=METRIC_NAMES_BARU)
        rusak.loc[0, "balanced_accuracy"] += 0.01
        rusak.to_csv(dj / "per_fold.csv", index=False)
        byte_rusak = (dj / "per_fold.csv").read_bytes()
        try:
            update_metrics("S01_SVM", results_dir=dj, verbose=False)
            tolak = False
        except AssertionError:
            tolak = (dj / "per_fold.csv").read_bytes() == byte_rusak
        ok_j = (lap1["ditulis"] and kolom_baru == METRIC_NAMES_BARU
                and list(sesudah_teks.columns)[posisi + 1:posisi + 3] == METRIC_NAMES_BARU
                and sesudah_teks[list(sebelum_teks.columns)].equals(sebelum_teks)
                and idempoten and tolak)
        cek("j", "update_metrics: hanya menambah mcc & g_mean setelah roc_auc, kolom lain persis, idempoten, "
            "menolak metrik lama yang berbeda", ok_j,
            f"kolom baru {kolom_baru} di posisi {posisi + 1}-{posisi + 2}; kolom lama identik (teks)? "
            f"{sesudah_teks[list(sebelum_teks.columns)].equals(sebelum_teks)}; selisih maks {lap1['selisih_maks']:.1e}\n"
            f"panggilan kedua: ditulis {lap2['ditulis']}, byte sama? {idempoten}\n"
            f"metrik lama diubah 0.01 -> AssertionError dan file tidak disentuh? {tolak}")

    n_lulus = sum(hasil.values())
    print(f"\nHasil: {n_lulus}/{len(hasil)} uji LULUS")
    return n_lulus == len(hasil)


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run_tests() else 1)
