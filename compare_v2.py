"""Tabel perbandingan v2 (probabilitas SVM dikalibrasi) + selisih terhadap v1.

Skenario berbasis SVM dibaca dari experiments_v2/, KNN tunggal dari experiments/ (tidak berubah).
Hasil disimpan di results_v2/perbandingan/.
"""
import json

import pandas as pd

from src import config
from src.evaluation import METRIC_LABELS, METRIC_NAMES
from src.statistik import compare_family

OUT = config.RESULTS_V2_DIR / "perbandingan"
OUT.mkdir(parents=True, exist_ok=True)
SK = sorted(config.SCENARIOS)
USULAN = "S07_LOF_SMOTE_Ensemble"


def muat(versi):
    data = {}
    for s in SK:
        f2 = config.EXPERIMENTS_V2_DIR / s / "results" / "per_fold.csv"
        f1 = config.EXPERIMENTS_DIR / s / "results" / "per_fold.csv"
        f = f2 if (versi == 2 and f2.exists()) else f1
        data[s] = pd.read_csv(f, float_precision="round_trip").sort_values(["seed", "fold"], ignore_index=True)
        assert len(data[s]) == 50, (s, len(data[s]))
    return data


if __name__ == "__main__":
    d1, d2 = muat(1), muat(2)
    ring = pd.DataFrame([{"skenario": s, **{f"{m}_mean": d2[s][m].mean() for m in METRIC_NAMES},
                          **{f"{m}_std": d2[s][m].std() for m in METRIC_NAMES}} for s in SK])
    ring.to_csv(OUT / "tabel_ringkasan.csv", index=False)
    ring.sort_values("balanced_accuracy_mean", ascending=False).to_csv(OUT / "tabel_ringkasan_urut_ba.csv", index=False)
    rata = ring.set_index("skenario")[[f"{m}_mean" for m in METRIC_NAMES]]
    rata.columns = METRIC_NAMES
    per = rata.rank(ascending=False, method="min").astype(int)
    per["rata_rata_peringkat"] = per[METRIC_NAMES].mean(axis=1).round(2)
    per = per.sort_values("rata_rata_peringkat")
    per.to_csv(OUT / "peringkat.csv")
    terbaik = pd.DataFrame([{"metrik": METRIC_LABELS[m], "skenario_terbaik": rata[m].idxmax(),
                             "nilai_terbaik": rata[m].max(), "nilai_S07": rata.loc[USULAN, m],
                             "peringkat_S07": int(per.loc[USULAN, m])} for m in METRIC_NAMES])
    terbaik.to_csv(OUT / "terbaik_per_metrik.csv", index=False)

    METRIK_UJI = ["balanced_accuracy", "specificity", "recall", "roc_auc", "mcc", "g_mean"]

    def keluarga(daftar, data):
        return pd.concat([compare_family(daftar, m, data=dict(data)).assign(
            peran="utama" if m == "balanced_accuracy" else "pendukung") for m in METRIK_UJI], ignore_index=True)

    uu = keluarga(config.MAIN_COMPARISONS, d2)
    uu.to_csv(OUT / "uji_utama.csv", index=False)
    keluarga(config.ORDER_COMPARISONS, d2).to_csv(OUT / "uji_urutan.csv", index=False)
    ut = keluarga(config.EXTRA_COMPARISONS, d2).drop(columns="p_holm")
    ut["signifikan"] = ut["p"] < config.ALPHA
    ut.to_csv(OUT / "uji_tambahan.csv", index=False)

    ENS = [s for s in SK if config.SCENARIOS[s]["model"] == "ens"]
    lab = lambda b: "{:.1f} : {:.1f}".format(*json.loads(b)["clf__weights"]).replace(".", ",")
    urut_lab = ["{:.1f} : {:.1f}".format(*w).replace(".", ",") for w in config.VOTING_WEIGHTS]
    bobot = pd.DataFrame({s: d2[s]["best_params"].map(lab).value_counts() for s in ENS})
    bobot = bobot.reindex(urut_lab).fillna(0).astype(int)
    bobot.index.name = "bobot (SVM : KNN)"
    bobot.to_csv(OUT / "distribusi_bobot_voting.csv")

    KUNCI = ["balanced_accuracy", "recall", "specificity", "roc_auc", "mcc", "g_mean"]
    banding = pd.DataFrame([{"skenario": s, **{f"{m}_v1": d1[s][m].mean() for m in KUNCI},
                             **{f"{m}_v2": d2[s][m].mean() for m in KUNCI}} for s in SK])
    banding.to_csv(OUT / "perbandingan_v1_v2.csv", index=False)

    pd.set_option("display.width", 200)
    print(banding[["skenario", "balanced_accuracy_v1", "balanced_accuracy_v2", "roc_auc_v1", "roc_auc_v2"]]
          .round(4).to_string(index=False))
    print("\nUJI UTAMA v2 (BA):")
    print(uu[uu.peran == "utama"][["A", "B", "mean_A", "mean_B", "selisih", "p", "p_holm", "signifikan"]]
          .round(4).to_string(index=False))
    print("\nTERBAIK PER METRIK v2:")
    print(terbaik.round(4).to_string(index=False))
    print("\nRATA-RATA PERINGKAT (5 teratas):")
    print(per["rata_rata_peringkat"].head(5).to_string())
    print("\nBOBOT v2:")
    print(bobot.to_string())
