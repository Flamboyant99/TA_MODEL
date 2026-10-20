"""
tuning.py
=========
Inner loop: memilih hyperparameter HANYA dari data outer train yang diberikan.
Langkah flowchart (kolom 2): INNER SPLIT (StratifiedGroupKFold k=3 per subjek) ->
TUNING BERTAHAP A/B/C -> BALANCED ACCURACY PADA INNER VALIDATION -> BEST HYPERPARAMETERS

Isi:
    1. make_inner_cv(seed)        -> pembagi inner fold (per subjek)
    2. Grid hyperparameter        -> lof_grid, svm_grid, knn_grid, weights_grid, stage_grids
    3. run_grid(...)              -> satu GridSearchCV (tanpa refit) pada inner fold
    4. tune(...)                  -> tuning satu skenario (satu tahap atau bertahap A/B/C)
    5. make_final_pipeline(...)   -> pipeline final dengan hyperparameter terbaik (belum di-fit)
    6. Uji otomatis               -> jalankan: python -m src.tuning

File ini TIDAK membuat outer loop (itu src/pipeline.py, langkah 8).
Semua angka grid, fold, scoring, dan n_jobs diambil dari src/config.py.
"""

import numpy as np
from sklearn.model_selection import GridSearchCV, ParameterGrid, StratifiedGroupKFold

from src import config
from src.models import make_ensemble, make_knn, make_model, make_svm   # juga memasang filter warning probability
from src.preprocessing import build_pipeline


# =====================================================================
# 1. INNER SPLIT
# =====================================================================
def make_inner_cv(seed):
    """Buat pembagi inner fold.

    Langkah flowchart: INNER SPLIT (StratifiedGroupKFold k=3 per subjek).

    Masukan : seed -> seed ulangan (42..51), sama dengan seed outer pada ulangan itu
    Keluaran: StratifiedGroupKFold(n_splits=config.N_INNER_FOLDS, shuffle=True, random_state=seed)
              (groups = subjek, jadi satu subjek tidak pernah ada di inner train dan inner validation sekaligus)
    """
    return StratifiedGroupKFold(n_splits=config.N_INNER_FOLDS, shuffle=True, random_state=seed)


# =====================================================================
# 2. GRID HYPERPARAMETER (dari config, tanpa hard-code)
# =====================================================================
def lof_grid(use_lof):
    """Grid LOF: {"lof__n_neighbors": [...], "lof__contamination": [...]} atau {} jika tanpa LOF."""
    if not use_lof:
        return {}
    return {f"lof__{k}": list(v) for k, v in config.LOF_GRID.items()}


def svm_grid():
    """Grid SVM tunggal: {"clf__C", "clf__gamma", "clf__kernel"} dari config.SVM_GRID."""
    return {f"clf__{k}": list(v) for k, v in config.SVM_GRID.items()}


def knn_grid():
    """Grid KNN tunggal: {"clf__n_neighbors"} dari config.KNN_GRID."""
    return {f"clf__{k}": list(v) for k, v in config.KNN_GRID.items()}


def weights_grid():
    """Grid bobot soft voting: {"clf__weights": [[0.1, 0.9], ..., [0.9, 0.1]]} dari config.VOTING_WEIGHTS."""
    return {"clf__weights": [list(w) for w in config.VOTING_WEIGHTS]}


def stage_grids(model_type, use_lof):
    """Susun grid per tahap tuning.

    Langkah flowchart: TUNING BERTAHAP A/B/C.

    Masukan : model_type ("svm", "knn", "ens"), use_lof (True/False)
    Keluaran: dict {nama_tahap: grid}
        svm -> {"tunggal": LOF x SVM}          (640 dengan LOF, 32 tanpa LOF)
        knn -> {"tunggal": LOF x KNN}          (100 dengan LOF, 5 tanpa LOF)
        ens -> {"A": LOF x SVM, "B": LOF x KNN, "C": LOF x bobot}   (640/100/180 atau 32/5/9)
    """
    lof = lof_grid(use_lof)
    if model_type == "svm":
        return {"tunggal": {**lof, **svm_grid()}}
    if model_type == "knn":
        return {"tunggal": {**lof, **knn_grid()}}
    if model_type == "ens":
        return {"A": {**lof, **svm_grid()}, "B": {**lof, **knn_grid()}, "C": {**lof, **weights_grid()}}
    raise ValueError(f"model_type {model_type!r} tidak dikenal. Pilih salah satu: 'svm', 'knn', 'ens'.")


# =====================================================================
# 3. SATU GRID SEARCH PADA INNER FOLD
# =====================================================================
def run_grid(pipeline, grid, X, y, groups, seed, scoring=None, n_jobs=None):
    """Cari kombinasi terbaik dari satu grid memakai inner fold.

    Langkah flowchart: BALANCED ACCURACY PADA INNER VALIDATION -> BEST HYPERPARAMETERS.

    Masukan :
        pipeline -> Pipeline dari build_pipeline (belum di-fit)
        grid     -> dict grid (nama parameter versi pipeline, mis. lof__n_neighbors)
        X, y, groups -> data OUTER TRAIN saja
        seed     -> seed inner fold
        scoring, n_jobs -> opsional, default config.SCORING dan config.N_JOBS
                           (hanya diganti untuk uji otomatis)
    Keluaran: dict {"best_params", "best_score" (rata-rata 3 inner fold), "n_kandidat"}
    Catatan : refit=False karena model final dilatih ulang di outer train (langkah 8).
              Jika skor seri, GridSearchCV memilih kandidat pertama (deterministik).
    """
    gs = GridSearchCV(pipeline, grid, cv=make_inner_cv(seed),
                      scoring=config.SCORING if scoring is None else scoring,
                      n_jobs=config.N_JOBS if n_jobs is None else n_jobs,
                      refit=False, error_score="raise")
    gs.fit(X, y, groups=groups)
    return {"best_params": dict(gs.best_params_),
            "best_score": float(gs.best_score_),
            "n_kandidat": len(gs.cv_results_["params"])}


# =====================================================================
# 4. TUNING SATU SKENARIO (SATU TAHAP ATAU BERTAHAP A/B/C)
# =====================================================================
def tune(X_train, y_train, groups_train, model_type, use_lof, use_smote, seed, class_weight=None,
         urutan=config.DEFAULT_URUTAN):
    """Tuning hyperparameter satu skenario pada satu outer train.

    Langkah flowchart: INNER SPLIT -> TUNING BERTAHAP A/B/C -> BEST HYPERPARAMETERS.

    Masukan :
        X_train, y_train, groups_train -> data OUTER TRAIN (data outer test tidak boleh masuk)
        model_type   -> "svm", "knn", atau "ens"
        use_lof      -> True = LOF ikut di-tuning (grid LOF), False = LOF dilewati
        use_smote    -> True = SMOTE ikut di semua tahap (parameter tetap)
        seed         -> seed inner fold
        class_weight -> diteruskan ke SVM (skenario T01)
        urutan       -> "lof_smote" (bawaan) atau "smote_lof" (S13-S15), diteruskan ke build_pipeline
    Proses  :
        svm / knn -> satu tahap: grid LOF x model
        ens       -> Tahap A: LOF x SVM   -> simpan SVM terbaik
                     Tahap B: LOF x KNN   -> simpan KNN terbaik
                     Tahap C: ensemble (SVM A + KNN B dikunci), grid LOF x bobot
                     LOF hasil A dan B hanya dipakai untuk mencari SVM/KNN;
                     LOF final dan bobot diambil dari Tahap C.
    Keluaran: dict
        best_params      -> nama parameter siap dipakai di pipeline final
                            (svm: lof__*, clf__C/gamma/kernel; knn: lof__*, clf__n_neighbors;
                             ens: lof__*, clf__svm__*, clf__knn__n_neighbors, clf__weights)
        best_score       -> rata-rata balanced accuracy 3 inner fold (tahap terakhir)
        tahap            -> {nama_tahap: {"best_params", "best_score", "n_kandidat", "pipeline"}}
        n_kandidat_total -> jumlah kandidat semua tahap
    """
    grids = stage_grids(model_type, use_lof)

    def jalankan(nama_tahap, model):
        pipe = build_pipeline(model, use_lof, use_smote, urutan=urutan)
        hasil = run_grid(pipe, grids[nama_tahap], X_train, y_train, groups_train, seed)
        hasil["pipeline"] = pipe            # pipeline yang dipakai tahap ini (belum di-fit)
        return hasil

    def ambil_clf(params):
        """{"clf__C": 10, "lof__...": ...} -> {"C": 10} (hanya parameter model)."""
        return {k.removeprefix("clf__"): v for k, v in params.items() if k.startswith("clf__")}

    if model_type in ("svm", "knn"):
        tahap = {"tunggal": jalankan("tunggal", make_model(model_type, class_weight=class_weight))}
        best_params = dict(tahap["tunggal"]["best_params"])
    else:
        a = jalankan("A", make_svm(class_weight=class_weight))
        svm_best = ambil_clf(a["best_params"])
        b = jalankan("B", make_knn())
        knn_best = ambil_clf(b["best_params"])
        c = jalankan("C", make_ensemble(svm=make_svm(**svm_best, class_weight=class_weight),
                                        knn=make_knn(**knn_best)))
        tahap = {"A": a, "B": b, "C": c}
        best_params = dict(c["best_params"])                    # lof__* final + clf__weights
        best_params.update({f"clf__svm__{k}": v for k, v in svm_best.items()})
        best_params.update({f"clf__knn__{k}": v for k, v in knn_best.items()})

    terakhir = list(tahap.values())[-1]
    return {
        "best_params": dict(sorted(best_params.items())),
        "best_score": terakhir["best_score"],
        "tahap": tahap,
        "n_kandidat_total": sum(t["n_kandidat"] for t in tahap.values()),
    }


# =====================================================================
# 5. PIPELINE FINAL
# =====================================================================
def make_final_pipeline(model_type, use_lof, use_smote, best_params, class_weight=None,
                        urutan=config.DEFAULT_URUTAN):
    """Bangun pipeline dengan hyperparameter terbaik hasil tune().

    Langkah flowchart: BEST HYPERPARAMETERS -> (dilatih ulang di outer train pada langkah 8).

    Masukan : model_type, use_lof, use_smote, best_params (dari tune), class_weight (T01),
              urutan ("lof_smote" atau "smote_lof")
    Keluaran: Pipeline scaler -> lof -> smote -> clf yang BELUM di-fit.
    """
    pipe = build_pipeline(make_model(model_type, class_weight=class_weight), use_lof, use_smote, urutan=urutan)
    return pipe.set_params(**best_params)


# =====================================================================
# 6. UJI OTOMATIS (jalankan: python -m src.tuning)
# =====================================================================
def _run_tests():
    """Uji a-i untuk inner loop dan tuning bertahap (i: urutan SMOTE -> LOF).

    Masukan : tidak ada (load_clean_data, outer StratifiedGroupKFold seed 42, outer train fold pertama).
    Keluaran: True jika semua uji LULUS dan perkiraan waktu <= 12 jam. Hasil dicetak ke layar.
    """
    import os
    import time

    from sklearn.metrics import balanced_accuracy_score

    from src.data import load_clean_data
    from src.evaluation import compute_metrics

    hasil = {}

    def cek(kode, nama, lulus, detail=""):
        hasil[kode] = bool(lulus)
        print(f"[{'LULUS' if lulus else 'GAGAL'}] {kode}. {nama}")
        if detail:
            print("        " + detail.replace("\n", "\n        "))

    def args_skenario(nama):
        s = config.SCENARIOS[nama]
        return dict(model_type=s["model"], use_lof=s["use_lof"], use_smote=s["use_smote"],
                    class_weight=s.get("class_weight"), urutan=s.get("urutan", config.DEFAULT_URUTAN))

    def tune_skenario(nama):
        t0 = time.perf_counter()
        r = tune(X_tr, y_tr, g_tr, seed=seed, **args_skenario(nama))
        return r, time.perf_counter() - t0

    X, y, groups, _ = load_clean_data()
    seed = config.RANDOM_STATE
    outer = StratifiedGroupKFold(n_splits=config.N_OUTER_FOLDS, shuffle=True, random_state=seed)
    tr, te = next(outer.split(X, y, groups))
    X_tr, y_tr, g_tr = X[tr], y[tr], groups[tr]
    X_te, y_te = X[te], y[te]
    print(f"Outer train fold 1 (seed {seed}): {len(tr)} baris, {len(set(g_tr))} subjek | "
          f"outer test {len(te)} baris | CPU {os.cpu_count()}, n_jobs={config.N_JOBS}\n")

    # a. Inner split: tidak ada subjek bocor, tiap inner validation punya subjek sehat (50 outer train)
    ok_a, min_subj, min_baris, n_inner, contoh = True, np.inf, np.inf, 0, []
    for s in config.REPEAT_SEEDS:
        o = StratifiedGroupKFold(n_splits=config.N_OUTER_FOLDS, shuffle=True, random_state=s)
        for k, (otr, _) in enumerate(o.split(X, y, groups), start=1):
            yo, go = y[otr], groups[otr]
            for j, (itr, iva) in enumerate(make_inner_cv(s).split(X[otr], yo, go), start=1):
                bocor = set(go[itr]) & set(go[iva])
                subj_sehat = len(set(go[iva][yo[iva] == 0]))
                baris_sehat = int((yo[iva] == 0).sum())
                ok_a &= (not bocor) and subj_sehat >= 1
                min_subj, min_baris = min(min_subj, subj_sehat), min(min_baris, baris_sehat)
                n_inner += 1
                if s == seed and k == 1:
                    contoh.append(f"seed {s} outer 1, inner {j}: train {len(itr)} / val {len(iva)} baris, "
                                  f"subjek sehat di val {subj_sehat} ({baris_sehat} baris), irisan {sorted(bocor)}")
    cek("a", "Inner split per subjek: tidak bocor, tiap inner validation punya subjek sehat", ok_a,
        "\n".join(contoh) + f"\nDicek {n_inner} inner fold (10 seed x 5 outer x 3 inner): "
        f"subjek sehat minimum di inner validation = {min_subj} ({min_baris} baris)")

    # b. Jumlah kandidat semua skenario di config.SCENARIOS
    harapan = {("ens", True): {"A": 640, "B": 100, "C": 180}, ("ens", False): {"A": 32, "B": 5, "C": 9},
               ("svm", True): {"tunggal": 640}, ("svm", False): {"tunggal": 32},
               ("knn", True): {"tunggal": 100}, ("knn", False): {"tunggal": 5}}
    ok_b, baris = True, []
    for nama, s in config.SCENARIOS.items():
        n = {t: len(ParameterGrid(g)) for t, g in stage_grids(s["model"], s["use_lof"]).items()}
        ok = n == harapan[(s["model"], s["use_lof"])]
        ok_b &= ok
        baris.append(f"{nama:24} {s['model']:3} LOF={s['use_lof']!s:5} -> {n} total {sum(n.values())}"
                     f"{'' if ok else '  <-- TIDAK SESUAI'}")
    cek("b", f"Jumlah kandidat {len(config.SCENARIOS)} skenario sesuai harapan", ok_b, "\n".join(baris))

    # c. S07: Tahap C memakai SVM dari A dan KNN dari B
    r07, t07_c = tune_skenario("S07_LOF_SMOTE_Ensemble")
    A, B, C = r07["tahap"]["A"], r07["tahap"]["B"], r07["tahap"]["C"]
    pc = C["pipeline"].get_params()
    bp = r07["best_params"]
    svm_a = {k.removeprefix("clf__"): v for k, v in A["best_params"].items() if k.startswith("clf__")}
    knn_b = {k.removeprefix("clf__"): v for k, v in B["best_params"].items() if k.startswith("clf__")}
    ok_c = (all(pc[f"clf__svm__{k}"] == v and bp[f"clf__svm__{k}"] == v for k, v in svm_a.items())
            and all(pc[f"clf__knn__{k}"] == v and bp[f"clf__knn__{k}"] == v for k, v in knn_b.items())
            and all(bp[k] == v for k, v in C["best_params"].items())
            and (A["n_kandidat"], B["n_kandidat"], C["n_kandidat"]) == (640, 100, 180))
    cek("c", "S07: Tahap C memakai SVM dari A dan KNN dari B; LOF & bobot final dari C", ok_c,
        f"Tahap A ({A['n_kandidat']}): {A['best_params']} skor {A['best_score']:.4f}\n"
        f"Tahap B ({B['n_kandidat']}): {B['best_params']} skor {B['best_score']:.4f}\n"
        f"Tahap C ({C['n_kandidat']}): {C['best_params']} skor {C['best_score']:.4f}\n"
        f"Pipeline Tahap C: svm C={pc['clf__svm__C']}, gamma={pc['clf__svm__gamma']}, "
        f"kernel={pc['clf__svm__kernel']}, knn k={pc['clf__knn__n_neighbors']}\n"
        f"best_params akhir: {bp}\nbest_score akhir {r07['best_score']:.4f} | waktu {t07_c:.1f} detik")

    # d. Inner validation tidak kena LOF/SMOTE: scorer pembungkus mencatat ukuran data yang dinilai
    dicatat = []

    def scorer_pencatat(estimator, X_val, y_val):
        dicatat.append((len(X_val), int((y_val == 0).sum()), int((y_val == 1).sum())))
        return balanced_accuracy_score(y_val, estimator.predict(X_val))

    grid_d = {"lof__n_neighbors": [5, 20], "lof__contamination": [0.05, 0.10]}
    rd = run_grid(build_pipeline(make_svm(), True, True), grid_d, X_tr, y_tr, g_tr, seed,
                  scoring=scorer_pencatat, n_jobs=1)     # n_jobs=1 supaya catatan tetap di proses ini
    asli = [(len(iva), int((y_tr[iva] == 0).sum()), int((y_tr[iva] == 1).sum()))
            for _, iva in make_inner_cv(seed).split(X_tr, y_tr, g_tr)]
    ok_d = sorted(dicatat) == sorted(asli * rd["n_kandidat"])
    cek("d", "Inner validation tidak kena LOF/SMOTE (ukuran yang dinilai == ukuran asli)", ok_d,
        f"ukuran inner validation asli (baris, sehat, Parkinson): {asli}\n"
        f"dinilai scorer ({len(dicatat)} panggilan = {rd['n_kandidat']} kandidat x 3 fold): "
        f"{sorted(set(dicatat))}")

    # e. best_score bisa dihitung ulang manual (S07 dan S03)
    def skor_manual(nama, best_params):
        a = args_skenario(nama)
        skor = []
        for itr, iva in make_inner_cv(seed).split(X_tr, y_tr, g_tr):
            p = make_final_pipeline(a["model_type"], a["use_lof"], a["use_smote"], best_params,
                                    class_weight=a["class_weight"], urutan=a["urutan"]).fit(X_tr[itr], y_tr[itr])
            skor.append(balanced_accuracy_score(y_tr[iva], p.predict(X_tr[iva])))
        return float(np.mean(skor)), skor

    r03, t03 = tune_skenario("S03_LOF_SVM")
    m07, s07 = skor_manual("S07_LOF_SMOTE_Ensemble", r07["best_params"])
    m03, s03 = skor_manual("S03_LOF_SVM", r03["best_params"])
    ok_e = abs(m07 - r07["best_score"]) <= 1e-9 and abs(m03 - r03["best_score"]) <= 1e-9
    cek("e", "best_score == rata-rata manual 3 inner fold (toleransi 1e-9)", ok_e,
        f"S07: manual {m07:.10f} {np.round(s07, 4).tolist()} | tune {r07['best_score']:.10f}\n"
        f"S03: manual {m03:.10f} {np.round(s03, 4).tolist()} | tune {r03['best_score']:.10f}")

    # f. Reproducible: tune S03 dua kali
    r03b, t03b = tune_skenario("S03_LOF_SVM")
    ok_f = r03["best_params"] == r03b["best_params"] and r03["best_score"] == r03b["best_score"]
    cek("f", "Reproducible: tune() S03 dua kali -> best_params & best_score identik", ok_f,
        f"run 1: {r03['best_params']} skor {r03['best_score']:.6f} ({t03:.1f} dtk)\n"
        f"run 2: {r03b['best_params']} skor {r03b['best_score']:.6f} ({t03b:.1f} dtk)")

    # g. Pipeline final S07 dan T01: fit di outer train, predict di outer test
    rT01, tT01 = tune_skenario("T01_LOF_SVM_ClassWeight")
    ok_g, baris = True, []
    for nama, r in [("S07_LOF_SMOTE_Ensemble", r07), ("T01_LOF_SVM_ClassWeight", rT01)]:
        a = args_skenario(nama)
        p = make_final_pipeline(a["model_type"], a["use_lof"], a["use_smote"], r["best_params"],
                                class_weight=a["class_weight"], urutan=a["urutan"]).fit(X_tr, y_tr)
        pred = p.predict(X_te)
        proba = p.predict_proba(X_te)[:, list(p.classes_).index(1)]
        m = compute_metrics(y_te, pred, proba)
        ok_g &= len(pred) == len(X_te)
        baris.append(f"{nama}: {r['best_params']}\n  pred {len(pred)}/{len(X_te)} | bal.acc {m['balanced_accuracy']:.4f}, "
                     f"recall {m['recall']:.4f}, spesifisitas {m['specificity']:.4f}, AUC {m['roc_auc']:.4f} "
                     f"(TN {m['tn']}, FP {m['fp']}, FN {m['fn']}, TP {m['tp']})")
    cek("g", "make_final_pipeline S07 & T01: fit di outer train, predict di outer test", ok_g, "\n".join(baris))

    # h. Waktu dan perkiraan total (semua skenario x 50 outer fold)
    _, t01 = tune_skenario("S01_SVM")
    _, t02 = tune_skenario("S02_KNN")
    _, t07 = tune_skenario("S07_LOF_SMOTE_Ensemble")
    biaya = {"svm": t01 / 32, "knn": t02 / 5, "ens": t07 / 920}     # detik per kandidat (3 inner fit)
    n_fold = config.N_REPEATS * config.N_OUTER_FOLDS
    baris, total = [], 0.0
    for nama, s in config.SCENARIOS.items():
        n = sum(len(ParameterGrid(g)) for g in stage_grids(s["model"], s["use_lof"]).values())
        per_fold = biaya[s["model"]] * n
        total += per_fold * n_fold
        baris.append(f"{nama:24} {n:4} kandidat -> ~{per_fold:6.1f} dtk/fold x {n_fold} = ~{per_fold * n_fold / 60:6.1f} menit")
    jam = total / 3600
    cek("h", "Perkiraan waktu total <= 12 jam", jam <= 12,
        f"Terukur: S01 {t01:.1f} dtk (32 kandidat), S02 {t02:.1f} dtk (5), S07 {t07:.1f} dtk (920)\n"
        f"Pembanding terukur: S03 {t03:.1f}/{t03b:.1f} dtk vs perkiraan {biaya['svm'] * 640:.1f} dtk; "
        f"T01 {tT01:.1f} dtk\n"
        f"Asumsi: waktu sebanding jumlah kandidat; svm = S01/32 per kandidat, knn = S02/5, ens = S07/920.\n"
        + "\n".join(baris) + f"\nPERKIRAAN TOTAL: ~{total / 60:.0f} menit = ~{jam:.2f} jam (fit final di outer belum dihitung, kecil)")

    # i. Urutan SMOTE -> LOF (S15): semua tahap dan pipeline final memakai urutan scaler, smote, lof, clf
    r15, t15 = tune_skenario("S15_SMOTE_LOF_Ensemble")
    a15 = args_skenario("S15_SMOTE_LOF_Ensemble")
    urutan_tahap = {t: [n for n, _ in v["pipeline"].steps] for t, v in r15["tahap"].items()}
    final15 = make_final_pipeline(a15["model_type"], a15["use_lof"], a15["use_smote"], r15["best_params"],
                                  class_weight=a15["class_weight"], urutan=a15["urutan"])
    m15, s15 = skor_manual("S15_SMOTE_LOF_Ensemble", r15["best_params"])
    harus = ["scaler", "smote", "lof", "clf"]
    ok_i = (a15["urutan"] == "smote_lof" and all(u == harus for u in urutan_tahap.values())
            and [n for n, _ in final15.steps] == harus
            and [v["n_kandidat"] for v in r15["tahap"].values()] == [640, 100, 180]
            and abs(m15 - r15["best_score"]) <= 1e-9
            and args_skenario("S07_LOF_SMOTE_Ensemble")["urutan"] == "lof_smote")
    cek("i", "S15 (SMOTE -> LOF): urutan step benar di tahap A/B/C dan pipeline final; best_score bisa diulang",
        ok_i, f"urutan per tahap: {urutan_tahap}\npipeline final: {[n for n, _ in final15.steps]}\n"
        f"best_params: {r15['best_params']}\nbest_score tune {r15['best_score']:.10f} | manual {m15:.10f} "
        f"| waktu {t15:.1f} dtk\nS07 tetap urutan: {args_skenario('S07_LOF_SMOTE_Ensemble')['urutan']}")

    n_lulus = sum(hasil.values())
    print(f"\nHasil: {n_lulus}/{len(hasil)} uji LULUS")
    return n_lulus == len(hasil)


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run_tests() else 1)
