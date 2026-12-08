"""Cek v2: tebakan SVM identik v1 dan probabilitas SVM tidak terbalik/konstan (50 fold S05)."""
import json
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src import config
from src.data import load_clean_data
from src.models import make_svm
from src.pipeline import make_outer_cv
from src.preprocessing import build_pipeline

warnings.filterwarnings("ignore")
X, y, g, _ = load_clean_data()
pf = pd.read_csv(config.EXPERIMENTS_DIR / "S05_LOF_SMOTE_SVM" / "results" / "per_fold.csv")
sama, terbalik, konstan, rentang = 0, 0, 0, []
for _, r in pf.iterrows():
    tr, te = list(make_outer_cv(int(r.seed)).split(X, y, g))[int(r.fold) - 1]
    bp = json.loads(r.best_params)
    lof = {k.split("__")[1]: v for k, v in bp.items() if k.startswith("lof__")}
    sv = dict(C=bp["clf__C"], gamma=bp["clf__gamma"], kernel=bp["clf__kernel"])
    lama = build_pipeline(make_svm(**sv, metode="libsvm"), True, True, lof).fit(X[tr], y[tr])
    baru = build_pipeline(make_svm(**sv), True, True, lof).fit(X[tr], y[tr])
    sama += (np.array_equal(lama.predict(X[te]), baru.predict(X[te]))
             and np.allclose(lama.decision_function(X[te]), baru.decision_function(X[te])))
    p = baru.predict_proba(X[te])[:, 1]
    rho = spearmanr(baru.decision_function(X[te]), p).statistic
    terbalik += rho < 0
    konstan += np.isnan(rho) or np.ptp(p) < 1e-9
    rentang.append(np.ptp(p))
print("Fold dengan tebakan dan skor keputusan identik v1:", sama, "/ 50")
print("Probabilitas terbalik:", terbalik, "| konstan:", konstan,
      "| median rentang probabilitas:", round(float(np.median(rentang)), 3))
