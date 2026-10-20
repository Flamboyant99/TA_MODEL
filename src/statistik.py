"""
statistik.py
============
Uji statistik untuk membandingkan dua skenario dari hasil 50 outer fold yang berpasangan.
Langkah flowchart: UJI STATISTIK (notebook 03_perbandingan)

Isi:
    1. corrected_resampled_ttest(...) -> uji t berpasangan terkoreksi (Nadeau & Bengio)
    2. holm(...)                      -> koreksi Holm step-down untuk banyak perbandingan
    3. compare_family(...)            -> satu keluarga perbandingan + koreksi Holm di dalamnya
    4. Uji otomatis                   -> jalankan: python -m src.statistik

Kenapa uji t biasa tidak cukup: 50 fold memakai data latih yang saling tumpang tindih, sehingga
hasil antar fold tidak benar-benar independen dan uji t biasa terlalu mudah "signifikan".
Koreksi Nadeau-Bengio memperbesar varians dengan faktor (1/J + n_test/n_train).

File ini hanya MEMBACA hasil (per_fold.csv); tidak melatih model.
"""

import numpy as np
import pandas as pd
from scipy import stats

from src import config


# =====================================================================
# 1. UJI t BERPASANGAN TERKOREKSI (NADEAU & BENGIO)
# =====================================================================
def corrected_resampled_ttest(a, b, metric="balanced_accuracy", ratio=None):
    """Bandingkan skenario B terhadap A dengan corrected resampled t-test.

    Langkah flowchart: UJI STATISTIK.

    Masukan :
        a, b   -> DataFrame per_fold dua skenario (kolom seed, fold, test_subjects, n_test, <metric>)
        metric -> nama kolom metrik yang dibandingkan (default balanced_accuracy)
        ratio  -> n_test / n_train; None = rata-rata per fold, n_train = 195 - n_test (dari kolom n_test)
    Rumus   :
        d = b - a per pasangan (seed, fold), J = jumlah pasangan (50)
        t = mean(d) / sqrt((1/J + ratio) * var(d, ddof=1)), df = J - 1, p dua sisi
    Keluaran: dict mean_a, mean_b, selisih (= mean_b - mean_a), t, df, p, ratio, J, n_naik, n_turun, n_sama.
              Bila var(d) = 0 -> t = NaN dan p = 1.0.
    Error   : ValueError bila pasangan (seed, fold) berbeda, test_subjects tidak identik, atau ada NaN.
    """
    kunci = ["seed", "fold"]
    for nama, df in (("a", a), ("b", b)):
        if df.duplicated(kunci).any():
            raise ValueError(f"{nama}: ada pasangan (seed, fold) ganda")
    if set(zip(a["seed"], a["fold"])) != set(zip(b["seed"], b["fold"])):
        raise ValueError("a dan b tidak berisi pasangan (seed, fold) yang sama")

    g = a[kunci + ["test_subjects", "n_test", metric]].merge(
        b[kunci + ["test_subjects", "n_test", metric]], on=kunci, suffixes=("_a", "_b"), validate="one_to_one")
    if not (g["test_subjects_a"] == g["test_subjects_b"]).all():
        raise ValueError("test_subjects a dan b berbeda pada fold yang sama (fold tidak berpasangan)")
    if not (g["n_test_a"] == g["n_test_b"]).all():
        raise ValueError("n_test a dan b berbeda pada fold yang sama")
    if g[[f"{metric}_a", f"{metric}_b"]].isna().any().any():
        raise ValueError(f"ada nilai NaN pada metrik {metric}")

    d = (g[f"{metric}_b"] - g[f"{metric}_a"]).to_numpy(dtype=float)
    J = len(d)
    if ratio is None:
        n_test = g["n_test_a"].to_numpy(dtype=float)
        ratio = float(np.mean(n_test / (config.EXPECTED["n_rows"] - n_test)))

    var_d = float(np.var(d, ddof=1))
    if var_d == 0:
        t, p = np.nan, 1.0
    else:
        t = float(np.mean(d) / np.sqrt((1 / J + ratio) * var_d))
        p = float(2 * stats.t.sf(abs(t), df=J - 1))

    return {
        "mean_a": float(g[f"{metric}_a"].mean()), "mean_b": float(g[f"{metric}_b"].mean()),
        "selisih": float(np.mean(d)), "t": t, "df": J - 1, "p": p, "ratio": ratio, "J": J,
        "n_naik": int((d > 0).sum()), "n_turun": int((d < 0).sum()), "n_sama": int((d == 0).sum()),
    }


# =====================================================================
# 2. KOREKSI HOLM
# =====================================================================
def holm(p_values):
    """Koreksi Holm (step-down) untuk m perbandingan dalam satu keluarga.

    Langkah flowchart: UJI STATISTIK (mengendalikan peluang salah "signifikan" karena banyak uji).

    Masukan : p_values -> daftar p mentah
    Proses  : urutkan p dari kecil ke besar; p_adj ke-i = (m - i) x p_(i) (i mulai 0),
              lalu dibuat monoton naik (maksimum kumulatif) dan dibatasi maksimal 1.
    Keluaran: numpy array p_adj dalam urutan ASLI masukan.
    """
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    urut = np.argsort(p, kind="stable")
    adj_urut = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[urut]))
    adj = np.empty(m)
    adj[urut] = adj_urut
    return adj


# =====================================================================
# 3. SATU KELUARGA PERBANDINGAN
# =====================================================================
def compare_family(daftar_perbandingan, metric="balanced_accuracy", data=None):
    """Jalankan uji untuk satu keluarga perbandingan, lalu koreksi Holm di dalam keluarga itu.

    Langkah flowchart: UJI STATISTIK (mis. config.MAIN_COMPARISONS atau config.ORDER_COMPARISONS).

    Masukan :
        daftar_perbandingan -> list (A, B, keterangan)
        metric              -> metrik yang diuji
        data                -> dict opsional {nama skenario: DataFrame per_fold}; None = dibaca dari experiments/
    Keluaran: DataFrame A, B, keterangan, metrik, mean_A, mean_B, selisih (B - A), t, df, p, p_holm,
              signifikan (p_holm < config.ALPHA), n_naik, n_turun, n_sama.
              Keluarga berisi 1 perbandingan -> p_holm = p (tanpa koreksi efektif).
    """
    from src.pipeline import load_results          # import di sini: hanya perlu bila data belum ada

    data = {} if data is None else data
    baris = []
    for A, B, ket in daftar_perbandingan:
        for nama in (A, B):
            if nama not in data:
                data[nama] = load_results(nama)
        r = corrected_resampled_ttest(data[A], data[B], metric=metric)
        baris.append({"A": A, "B": B, "keterangan": ket, "metrik": metric,
                      "mean_A": r["mean_a"], "mean_B": r["mean_b"], "selisih": r["selisih"],
                      "t": r["t"], "df": r["df"], "p": r["p"],
                      "n_naik": r["n_naik"], "n_turun": r["n_turun"], "n_sama": r["n_sama"]})
    hasil = pd.DataFrame(baris)
    hasil.insert(hasil.columns.get_loc("p") + 1, "p_holm", holm(hasil["p"]))
    hasil.insert(hasil.columns.get_loc("p_holm") + 1, "signifikan", hasil["p_holm"] < config.ALPHA)
    return hasil


# =====================================================================
# 4. UJI OTOMATIS (jalankan: python -m src.statistik)
# =====================================================================
def _run_tests():
    """Uji a-f untuk fungsi statistik. Hanya membaca experiments/, tidak menulis apa pun.

    Masukan : tidak ada.
    Keluaran: True jika semua uji LULUS. Hasil tiap uji dicetak ke layar.
    """
    import importlib.util

    hasil = {}

    def cek(kode, nama, lulus, detail=""):
        hasil[kode] = bool(lulus)
        print(f"[{'LULUS' if lulus else 'GAGAL'}] {kode}. {nama}")
        if detail:
            print("        " + detail.replace("\n", "\n        "))

    def contoh(nilai, seeds=None, subjek="S01;S02", n_test=39):
        """DataFrame per_fold buatan: satu baris per (seed, fold)."""
        n = len(nilai)
        seeds = list(range(42, 42 + n)) if seeds is None else seeds
        return pd.DataFrame({"seed": seeds, "fold": [1] * n, "test_subjects": [subjek] * n,
                             "n_test": [n_test] * n, "balanced_accuracy": nilai})

    # a. Rumus t cocok dengan hitungan manual (dengan dan tanpa ratio)
    a = contoh([0.60, 0.70, 0.65, 0.80, 0.55, 0.75, 0.62, 0.68, 0.71, 0.66])
    b = contoh([0.66, 0.72, 0.70, 0.79, 0.61, 0.80, 0.64, 0.74, 0.70, 0.73])
    d = b["balanced_accuracy"].to_numpy() - a["balanced_accuracy"].to_numpy()
    J, rasio = len(d), 39 / (195 - 39)
    t_manual = d.mean() / np.sqrt((1 / J + rasio) * d.var(ddof=1))
    p_manual = 2 * (1 - stats.t.cdf(abs(t_manual), J - 1))
    r = corrected_resampled_ttest(a, b)
    r0 = corrected_resampled_ttest(a, b, ratio=0.0)           # ratio 0 = uji t berpasangan biasa
    t_scipy = stats.ttest_rel(b["balanced_accuracy"], a["balanced_accuracy"])
    ok_a = (np.isclose(r["t"], t_manual) and np.isclose(r["p"], p_manual) and r["df"] == 9
            and np.isclose(r["ratio"], rasio) and np.isclose(r0["t"], t_scipy.statistic)
            and np.isclose(r0["p"], t_scipy.pvalue) and (r["n_naik"], r["n_turun"], r["n_sama"]) == (8, 2, 0))
    cek("a", "Rumus t terkoreksi == hitungan manual; ratio 0 == scipy ttest_rel", ok_a,
        f"mean(d) {d.mean():.4f}, var(d) {d.var(ddof=1):.6f}, J {J}, ratio 39/156 = {rasio:.4f}\n"
        f"t fungsi {r['t']:.6f} | manual {t_manual:.6f}; p fungsi {r['p']:.6f} | manual {p_manual:.6f}\n"
        f"ratio=0: t {r0['t']:.6f} | scipy {t_scipy.statistic:.6f}; p {r0['p']:.6f} | scipy {t_scipy.pvalue:.6f}\n"
        f"naik {r['n_naik']}, turun {r['n_turun']}, sama {r['n_sama']}")

    # b. var(d) = 0 -> t NaN, p 1.0 (selisih konstan dan selisih nol)
    r_konst = corrected_resampled_ttest(a, a.assign(balanced_accuracy=a["balanced_accuracy"] + 0.05))
    r_nol = corrected_resampled_ttest(a, a.copy())
    ok_b = (np.isnan(r_konst["t"]) and r_konst["p"] == 1.0 and np.isnan(r_nol["t"]) and r_nol["p"] == 1.0
            and r_nol["n_sama"] == 10)
    cek("b", "var(d) = 0 -> t NaN, p 1.0", ok_b,
        f"selisih konstan 0.05: t {r_konst['t']}, p {r_konst['p']} | selisih nol: t {r_nol['t']}, p {r_nol['p']}, "
        f"sama {r_nol['n_sama']}")

    # c. Pasangan tidak cocok -> ValueError
    kasus = {
        "seed berbeda": (a, contoh(list(b["balanced_accuracy"]), seeds=list(range(100, 110)))),
        "test_subjects berbeda": (a, contoh(list(b["balanced_accuracy"]), subjek="S01;S03")),
        "n_test berbeda": (a, contoh(list(b["balanced_accuracy"]), n_test=40)),
        "ada NaN": (a, b.assign(balanced_accuracy=[np.nan] + list(b["balanced_accuracy"][1:]))),
    }
    tertolak = {}
    for nama, (x, y) in kasus.items():
        try:
            corrected_resampled_ttest(x, y)
            tertolak[nama] = False
        except ValueError:
            tertolak[nama] = True
    cek("c", "Pasangan tidak cocok / NaN -> ValueError", all(tertolak.values()), str(tertolak))

    # d. Holm: contoh hitung manual (+ statsmodels bila terpasang)
    p_in = [0.01, 0.04, 0.03, 0.005]
    # urut: 0.005x4=0.02, 0.01x3=0.03, 0.03x2=0.06, 0.04x1=0.04 -> monoton: 0.02, 0.03, 0.06, 0.06
    harapan = np.array([0.03, 0.06, 0.06, 0.02])
    ok_d = np.allclose(holm(p_in), harapan) and np.allclose(holm([0.5, 0.6]), [1.0, 1.0]) \
        and np.allclose(holm([0.02]), [0.02])
    detail = f"p {p_in} -> holm {np.round(holm(p_in), 4).tolist()} | manual {harapan.tolist()}\n" \
             f"batas 1: holm([0.5, 0.6]) = {holm([0.5, 0.6]).tolist()} | satu uji: holm([0.02]) = {holm([0.02]).tolist()}"
    if importlib.util.find_spec("statsmodels"):
        from statsmodels.stats.multitest import multipletests
        sm = multipletests(p_in, method="holm")[1]
        ok_d &= np.allclose(holm(p_in), sm)
        detail += f"\nstatsmodels: {np.round(sm, 4).tolist()}"
    else:
        detail += "\nstatsmodels tidak terpasang -> pembanding statsmodels dilewati"
    cek("d", "Holm step-down == hitungan manual (monoton, maks 1)", ok_d, detail)

    # e. Uji nyata: S08 vs S07 (balanced accuracy) dari file hasil
    from src.pipeline import load_results
    s08, s07 = load_results("S08_Ensemble"), load_results("S07_LOF_SMOTE_Ensemble")
    r = corrected_resampled_ttest(s08, s07)
    rasio_cek = float(np.mean(s07["n_test"] / (195 - s07["n_test"])))
    ok_e = r["J"] == 50 and r["df"] == 49 and np.isclose(r["ratio"], rasio_cek) and 0 <= r["p"] <= 1
    cek("e", "Uji nyata S08 (A) vs S07 (B), balanced accuracy", ok_e,
        f"mean S08 {r['mean_a']:.4f}, mean S07 {r['mean_b']:.4f}, selisih {r['selisih']:+.4f}\n"
        f"t {r['t']:.4f}, df {r['df']}, p {r['p']:.4f}, ratio n_test/n_train {r['ratio']:.4f} (J = {r['J']})\n"
        f"fold naik {r['n_naik']}, turun {r['n_turun']}, sama {r['n_sama']}")

    # f. compare_family: kolom lengkap, Holm diterapkan di dalam keluarga
    fam = compare_family(config.MAIN_COMPARISONS, "balanced_accuracy")
    kolom = ["A", "B", "keterangan", "metrik", "mean_A", "mean_B", "selisih", "t", "p", "p_holm",
             "signifikan", "n_naik", "n_turun"]
    ok_f = (all(k in fam.columns for k in kolom) and len(fam) == 6
            and np.allclose(fam["p_holm"], holm(fam["p"])) and (fam["p_holm"] >= fam["p"]).all())
    cek("f", "compare_family(MAIN_COMPARISONS): 6 baris, kolom lengkap, p_holm = holm(p)", ok_f,
        fam[["A", "B", "selisih", "t", "p", "p_holm", "signifikan"]].round(4).to_string(index=False))

    n_lulus = sum(hasil.values())
    print(f"\nHasil: {n_lulus}/{len(hasil)} uji LULUS")
    return n_lulus == len(hasil)


if __name__ == "__main__":
    import sys
    sys.exit(0 if _run_tests() else 1)
