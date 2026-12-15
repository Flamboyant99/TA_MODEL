"""Gambar 4.1-4.7 dan tabel Bab 4 (hasil v2, probabilitas SVM dikalibrasi).

Jalankan dari mana saja:  python gambar_bab4_v2.py
Membaca experiments_v2/ (skenario berbasis SVM) dan experiments/ (KNN tunggal dan hasil v1),
menulis PNG dan tabel_bab4_v2.json ke results_v2/bab4/.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, MultipleLocator
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402
from src.statistik import corrected_resampled_ttest  # noqa: E402

OUT = config.RESULTS_V2_DIR / "bab4"
OUT.mkdir(parents=True, exist_ok=True)
SK = sorted(config.SCENARIOS)
kode = lambda s: s.split("_")[0]
nama = {kode(s): s for s in SK}
N = config.EXPECTED["n_rows"]


def muat(v):
    d = {}
    for s in SK:
        f2 = config.EXPERIMENTS_V2_DIR / s / "results" / "per_fold.csv"
        f1 = config.EXPERIMENTS_DIR / s / "results" / "per_fold.csv"
        f = f2 if (v == 2 and f2.exists()) else f1
        d[kode(s)] = pd.read_csv(f, float_precision="round_trip").sort_values(["seed", "fold"], ignore_index=True)
    return d


def pred(k, v):
    f2 = config.EXPERIMENTS_V2_DIR / nama[k] / "results" / "predictions.csv"
    f1 = config.EXPERIMENTS_DIR / nama[k] / "results" / "predictions.csv"
    return pd.read_csv(f2 if (v == 2 and f2.exists()) else f1, float_precision="round_trip")


D, D1 = muat(2), muat(1)
P = {k: pred(k, 2) for k in ["S05", "S06", "S07", "S08"]}
P1 = {"S05": pred("S05", 1)}
bobot_svm = lambda DD, k: DD[k].best_params.apply(lambda b: round(json.loads(b)["clf__weights"][0], 1))


def selang_kepercayaan(a, b, metric):
    """SK 95% terkoreksi Nadeau-Bengio untuk rata-rata selisih (b - a)."""
    g = a[["seed", "fold", "n_test", metric]].merge(b[["seed", "fold", metric]], on=["seed", "fold"],
                                                     suffixes=("_a", "_b"), validate="one_to_one")
    d = (g[f"{metric}_b"] - g[f"{metric}_a"]).to_numpy(float)
    J = len(d)
    ratio = float(np.mean(g["n_test"] / (N - g["n_test"])))
    se = np.sqrt((1 / J + ratio) * np.var(d, ddof=1))
    t = st.t.ppf(0.975, df=J - 1)
    return float(np.mean(d)), float(np.mean(d) - t * se), float(np.mean(d) + t * se)


# ------------------------------------------------------------------ gaya
ORANYE, BIRU, AQUA = "#eb6834", "#2a78d6", "#1baf7a"
TEKS, TEKS2, GRID, ABU, ABU_T = "#0b0b0b", "#52514e", "#e4e3df", "#c9c8c3", "#8a8984"
plt.rcParams.update({
    "font.family": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "font.size": 9,
    "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "axes.edgecolor": TEKS2, "axes.labelcolor": TEKS, "xtick.color": TEKS2, "ytick.color": TEKS2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "legend.frameon": False,
    "xtick.direction": "out", "ytick.direction": "out",
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "figure.facecolor": "white"})
LEBAR = 14 / 2.54
koma1 = FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ","))


def label_skenario(ax, k_list):
    ax.set_yticklabels([("S07 (usulan)" if k == "S07" else k) for k in k_list])
    for lbl in ax.get_yticklabels():
        if lbl.get_text().startswith("S07"):
            lbl.set_fontweight("bold"); lbl.set_color(TEKS)


def simpan(fig, nama_file):
    fig.savefig(OUT / nama_file); plt.close(fig); print("disimpan:", OUT / nama_file)


# ------------------------------------------------------------- Gambar 4.1
URUT = sorted(D)
med = {k: D[k].balanced_accuracy.median() for k in URUT}
srt = sorted(URUT, key=lambda k: med[k])
fig, ax = plt.subplots(figsize=(LEBAR, 4.6))
bp = ax.boxplot([D[k].balanced_accuracy for k in srt], orientation="horizontal", widths=0.6, patch_artist=True,
                medianprops=dict(color=TEKS, lw=1.2), whiskerprops=dict(color=ABU_T, lw=0.8),
                capprops=dict(color=ABU_T, lw=0.8), flierprops=dict(marker="o", ms=3, mfc="none", mec=ABU_T, mew=0.6))
for k, box in zip(srt, bp["boxes"]):
    box.set(facecolor=ORANYE if k == "S07" else "#ebeae6", edgecolor=ORANYE if k == "S07" else ABU_T, lw=0.8)
for i, k in enumerate(srt):
    ax.plot(D[k].balanced_accuracy.mean(), i + 1, marker="D", ms=3.5, color="white" if k == "S07" else TEKS,
            mec=TEKS, mew=0.6, zorder=5)
ax.set_yticks(range(1, len(srt) + 1)); label_skenario(ax, srt)
ax.axvline(0.5, color=TEKS2, lw=0.7, ls=(0, (3, 3)))
ax.text(0.505, len(srt) + 0.55, "tebakan acak", color=TEKS2, fontsize=8, va="bottom")
ax.set_xlim(0.25, 1.02); ax.set_ylim(0.4, len(srt) + 1.2); ax.xaxis.set_major_formatter(koma1)
ax.set_xlabel("Balanced accuracy per fold (50 fold)")
ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.plot([], [], marker="D", ls="none", ms=3.5, color=TEKS, label="rata-rata")
ax.plot([], [], color=TEKS, lw=1.2, label="median")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, handlelength=1.4)
simpan(fig, "gambar_4_1_boxplot_ba.png")

# ------------------------------------------------------------- Gambar 4.2
grpA = ["S01", "S02", "S03", "S04", "S08", "S09"]
grpB = ["S10", "S11", "S12", "S05", "S06", "S07", "S13", "S14", "S15", "T01"]
baris_k = grpA + grpB
y = {k: len(baris_k) - i + (1.1 if k in grpA else 0) for i, k in enumerate(baris_k)}
fig, ax = plt.subplots(figsize=(LEBAR, 4.4))
for k in baris_k:
    r, s = D[k].recall.mean(), D[k].specificity.mean()
    ax.plot([r, s], [y[k], y[k]], color=ABU, lw=1.6, solid_capstyle="round", zorder=1)
    ax.plot(r, y[k], "o", ms=6, color=BIRU, mec="white", mew=0.8, zorder=3)
    ax.plot(s, y[k], "s", ms=5.5, color=AQUA, mec="white", mew=0.8, zorder=3)
ax.set_yticks([y[k] for k in baris_k]); label_skenario(ax, baris_k)
ax.axhline((y["S09"] + y["S10"]) / 2, color=ABU, lw=0.6)
ax.text(0.015, y["S01"] + 0.55, "Tanpa penyeimbangan kelas", fontsize=8, color=TEKS2, va="bottom")
ax.text(0.015, y["S10"] + 0.5, "Dengan penyeimbangan kelas (SMOTE atau pembobotan kelas)", fontsize=8, color=TEKS2, va="bottom")
ax.set_xlim(0, 1); ax.set_ylim(0.3, y["S01"] + 1.4); ax.xaxis.set_major_formatter(koma1)
ax.set_xlabel("Nilai rata-rata 50 fold")
ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.plot([], [], "o", ms=6, color=BIRU, label="Recall"); ax.plot([], [], "s", ms=5.5, color=AQUA, label="Specificity")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2)
simpan(fig, "gambar_4_2_recall_specificity.png")

# ------------------------------------------------------------- Gambar 4.3
cmap = LinearSegmentedColormap.from_list("biru", ["#f3f7fd", "#9fc2ee", BIRU, "#174a8a"])
judul = {"S08": "S08 (ensemble tanpa LOF dan SMOTE)", "S07": "S07 (LOF + SMOTE + ensemble, usulan)",
         "S05": "S05 (LOF + SMOTE + SVM)", "S06": "S06 (LOF + SMOTE + KNN)"}
fig, axs = plt.subplots(2, 2, figsize=(LEBAR, 5.0))
for ax, k in zip(axs.flat, ["S08", "S07", "S05", "S06"]):
    d = D[k]
    cm = np.array([[d.tn.sum(), d.fp.sum()], [d.fn.sum(), d.tp.sum()]])
    pct = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(pct, cmap=cmap, vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            teks = f"{cm[i, j]:,}".replace(",", ".") + "\n" + f"({pct[i, j] * 100:.1f}%)".replace(".", ",")
            ax.text(j, i, teks, ha="center", va="center", fontsize=8.5, color="white" if pct[i, j] > 0.55 else TEKS)
    ax.set_xticks([0, 1], ["Sehat", "Parkinson"]); ax.set_yticks([0, 1], ["Sehat", "Parkinson"])
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Kelas asli")
    ax.set_title(judul[k], fontweight="bold" if k == "S07" else "normal", pad=4, fontsize=9)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
fig.tight_layout(h_pad=1.2, w_pad=1.5)
simpan(fig, "gambar_4_3_confusion_matrix.png")

# ------------------------------------------------------------- Gambar 4.4
grid = np.linspace(0, 1, 201)


def roc_rata2(p):
    tprs = []
    for _, g in p.groupby(["seed", "fold"]):
        fpr, tpr, _ = roc_curve(g.y_true, g.proba_pd)
        t = np.interp(grid, fpr, tpr); t[0] = 0; tprs.append(t)
    tprs = np.array(tprs); m = tprs.mean(0); m[-1] = 1
    return m, tprs.std(0)


R = {k: roc_rata2(P[k]) for k in ["S07", "S05", "S06", "S08"]}
gaya = {"S07": (ORANYE, "-", 2.0), "S05": (BIRU, (0, (5, 2)), 1.4), "S06": (AQUA, (0, (1, 1.5)), 1.6),
        "S08": (TEKS2, (0, (6, 2, 1, 2)), 1.3)}
fig, ax = plt.subplots(figsize=(LEBAR * 0.72, LEBAR * 0.66))
m7, s7 = R["S07"]
ax.fill_between(grid, np.clip(m7 - s7, 0, 1), np.clip(m7 + s7, 0, 1), color=ORANYE, alpha=0.10, lw=0)
for k, (c, ls, lw) in gaya.items():
    auc = D[k].roc_auc.mean()
    ax.plot(grid, R[k][0], color=c, ls=ls, lw=lw,
            label=f"{k}{' (usulan)' if k == 'S07' else ''}, AUC = {auc:.3f}".replace(".", ","))
ax.plot([0, 1], [0, 1], color=TEKS2, lw=0.7, ls=(0, (3, 3)), label="Tebakan acak")
ax.fill_between([], [], color=ORANYE, alpha=0.10, label="S07 ± 1 standar deviasi")
ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.set_aspect("equal")
ax.xaxis.set_major_formatter(koma1); ax.yaxis.set_major_formatter(koma1)
ax.set_xlabel("False positive rate (1 − specificity)"); ax.set_ylabel("True positive rate (recall)")
ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(loc="lower right", fontsize=8, handlelength=2.6)
simpan(fig, "gambar_4_4_roc.png")

# ------------------------------------------------------------- Gambar 4.5
label_p = ["LOF tanpa SMOTE", "LOF dengan SMOTE", "SMOTE tanpa LOF", "SMOTE dengan LOF", "Ensemble vs SVM", "Ensemble vs KNN"]
rng = np.random.default_rng(config.RANDOM_STATE)
fig, ax = plt.subplots(figsize=(LEBAR, 3.9))
for i, ((A, B, _), lab) in enumerate(zip(config.MAIN_COMPARISONS, label_p)):
    yy = len(label_p) - i
    g = D[kode(A)][["seed", "fold", "balanced_accuracy"]].merge(D[kode(B)][["seed", "fold", "balanced_accuracy"]], on=["seed", "fold"])
    d = g.balanced_accuracy_y - g.balanced_accuracy_x
    ax.scatter(d, yy + rng.uniform(-0.22, 0.22, len(d)), s=7, color=ABU_T, alpha=0.55, lw=0, zorder=2)
    sel, lo, hi = selang_kepercayaan(D[kode(A)], D[kode(B)], "balanced_accuracy")
    ax.plot([lo, hi], [yy, yy], color=TEKS, lw=2.0, solid_capstyle="round", zorder=3)
    ax.plot(sel, yy, "D", ms=5.5, color=TEKS, mec="white", mew=0.8, zorder=4)
ax.axvline(0, color=TEKS2, lw=0.8)
ax.set_yticks([len(label_p) - i for i in range(len(label_p))],
              [f"{kode(B)} − {kode(A)}\n{lab}" for (A, B, _), lab in zip(config.MAIN_COMPARISONS, label_p)])
ax.set_xlim(-0.5, 0.5); ax.set_ylim(0.4, len(label_p) + 0.6); ax.xaxis.set_major_formatter(koma1)
ax.set_xlabel("Selisih balanced accuracy per fold (skenario kedua − skenario pertama)")
ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.scatter([], [], s=7, color=ABU_T, label="selisih per fold")
ax.plot([], [], "D", ms=5.5, color=TEKS, mec="white", mew=0.8, label="rata-rata selisih")
ax.plot([], [], color=TEKS, lw=2.0, label="selang kepercayaan 95%")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
simpan(fig, "gambar_4_5_selisih_ba.png")

# ------------------------------------------------------------- Gambar 4.6
bobot = [round(0.1 * i, 1) for i in range(1, 10)]
hitung_bobot = lambda DD, k: [int((bobot_svm(DD, k) == b).sum()) for b in bobot]
c7, c8 = hitung_bobot(D, "S07"), hitung_bobot(D, "S08")
x = np.arange(len(bobot)); lb = 0.38
fig, ax = plt.subplots(figsize=(LEBAR, 2.9))
b1 = ax.bar(x - lb / 2 - 0.01, c7, lb, color=ORANYE, label="S07 (LOF + SMOTE + ensemble)")
b2 = ax.bar(x + lb / 2 + 0.01, c8, lb, color=TEKS2, label="S08 (ensemble tanpa LOF dan SMOTE)")
for bars in (b1, b2):
    for r in bars:
        if r.get_height() > 0:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.3, str(int(r.get_height())),
                    ha="center", va="bottom", fontsize=7.5, color=TEKS2)
ax.set_xticks(x, [f"{b:.1f} : {1 - b:.1f}".replace(".", ",") for b in bobot])
ax.set_xlabel("Bobot soft voting (SVM : KNN)"); ax.set_ylabel("Jumlah fold (dari 50)")
ax.set_ylim(0, 19); ax.yaxis.set_major_locator(MultipleLocator(5))
ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(loc="upper center")
simpan(fig, "gambar_4_6_bobot_voting.png")

# ------------------------------------------------------------- Gambar 4.7
def diag(p):
    rows = []
    for (s, f), g in p.groupby(["seed", "fold"]):
        rows.append(dict(seed=s, fold=f, auc=roc_auc_score(g.y_true, g.proba_pd)))
    return pd.DataFrame(rows)


GG = diag(P1["S05"]).merge(diag(P["S05"]), on=["seed", "fold"], suffixes=("_1", "_2"))
m = P1["S05"].merge(P["S05"], on=["seed", "fold", "index_baris"], suffixes=("_1", "_2"))
rho = m.groupby(["seed", "fold"]).apply(
    lambda g: st.spearmanr(g.proba_pd_1, g.proba_pd_2).statistic if g.proba_pd_1.nunique() > 1 else np.nan,
    include_groups=False)
rho_al = rho.reindex(pd.MultiIndex.from_frame(GG[["seed", "fold"]])).to_numpy()
kat = np.where(np.isnan(rho_al), "konstan", np.where(rho_al < 0, "terbalik", "normal"))
fig = plt.figure(figsize=(LEBAR, 3.0))
gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.25], wspace=0.42)
ax = fig.add_subplot(gs[0])
ax.plot([0, 1], [0, 1], color=TEKS2, lw=0.7, ls=(0, (3, 3)), zorder=1)
for kk, (mk, fc, ec, lab) in {"normal": ("o", BIRU, "white", "fold lain"), "terbalik": ("^", TEKS, TEKS, "probabilitas v1 terbalik"),
                               "konstan": ("s", "none", TEKS, "probabilitas v1 konstan")}.items():
    s = kat == kk
    ax.scatter(GG.auc_1[s], GG.auc_2[s], marker=mk, s=22, facecolors=fc, edgecolors=ec, linewidths=0.7,
               label=f"{lab} ({int(s.sum())})", zorder=3)
ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03); ax.set_aspect("equal")
ax.xaxis.set_major_formatter(koma1); ax.yaxis.set_major_formatter(koma1)
ax.set_xlabel("ROC-AUC sebelum kalibrasi (v1)"); ax.set_ylabel("ROC-AUC sesudah kalibrasi (v2)")
ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.set_title("(a) SVM tunggal S05, per fold", fontsize=9, loc="left", pad=6)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), fontsize=8, handletextpad=0.3, borderaxespad=0)
ax2 = fig.add_subplot(gs[1])
cv1, cv2 = hitung_bobot(D1, "S07"), hitung_bobot(D, "S07")
r1 = ax2.bar(x - lb / 2 - 0.01, cv1, lb, color=ABU, label="sebelum kalibrasi (v1)")
r2 = ax2.bar(x + lb / 2 + 0.01, cv2, lb, color=ORANYE, label="sesudah kalibrasi (v2)")
for bars in (r1, r2):
    for r in bars:
        if r.get_height() > 0:
            ax2.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.4, str(int(r.get_height())),
                     ha="center", va="bottom", fontsize=7, color=TEKS2)
ax2.set_xticks(x, [f"{b:.1f}".replace(".", ",") for b in bobot])
ax2.set_xlabel("Bobot SVM (bobot KNN = 1 − bobot SVM)"); ax2.set_ylabel("Jumlah fold (dari 50)")
ax2.set_ylim(0, 33); ax2.yaxis.set_major_locator(MultipleLocator(10))
ax2.grid(axis="y", color=GRID, lw=0.6); ax2.set_axisbelow(True)
ax2.set_title("(b) Bobot soft voting terpilih pada S07", fontsize=9, loc="left", pad=6)
ax2.legend(loc="upper center", fontsize=8)
simpan(fig, "gambar_4_7_kalibrasi_svm.png")
print("fold terbalik:", int((kat == "terbalik").sum()), "| konstan:", int((kat == "konstan").sum()),
      "| bobot S07 v1:", cv1, "| v2:", cv2)
