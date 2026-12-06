from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression


def expected_calibration_error(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1); ids = np.clip(np.digitize(p, edges) - 1, 0, bins-1)
    ece = 0.; rows = []
    for b in range(bins):
        m = ids == b
        if m.any():
            obs = y[m].mean(); pred = p[m].mean(); n = int(m.sum())
            ece += m.mean() * abs(obs - pred)
            rows.append({"bin": b+1, "mean_predicted_probability": pred, "observed_frequency": obs, "bin_count": n})
    return float(ece), pd.DataFrame(rows)


def calibration_slope_intercept(y, p):
    eps = 1e-6; p = np.clip(p, eps, 1-eps); logit = np.log(p/(1-p))
    fit = LogisticRegression().fit(logit.reshape(-1, 1), y)
    return float(fit.coef_[0,0]), float(fit.intercept_[0])


def lac_conformal_sets(cal_y, cal_proba, test_proba, classes, alpha=.10):
    scores = np.array([1-cal_proba[i, classes.index(y)] for i, y in enumerate(cal_y)])
    level = min(1., np.ceil((len(scores)+1)*(1-alpha))/len(scores))
    qhat = np.quantile(scores, level, method="higher")
    sets = [[classes[j] for j,p in enumerate(row) if 1-p <= qhat] for row in test_proba]
    return qhat, sets
