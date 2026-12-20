"""Trackify: təcrübələr (overfitting yoxlaması).

Sual: Ridge reqressiya sadə ən kiçik kvadratlar (OLS) və "son 7 gün" bazasından yaxşıdırmı,
və alpha (cərimə) dəyişəndə model məlumatı əzbərləyirmi (train xətası << test xətası)?

Üsul: zamana görə sürüşən yoxlama (TimeSeriesSplit): hər dəfə yalnız keçmişdə öyrədir,
sonrakı 14 günü test edir. Təsadüfi qarışdırma yoxdur, çünki məlumat zaman ardıcıllığıdır.

İstifadə:  python src/experiments.py [--data data/sample_ledger.csv]
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preprocessing as pp  # noqa: E402
import training as tr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ALPHAS = [0.1, 1.0, 10.0, 100.0]
FEATURES = ["dow", "t"]


def build(name: str):
    m = tr.make_model()
    if name == "OLS":
        m.set_params(reg=LinearRegression())
    else:
        m.set_params(reg__alpha=float(name.split("=")[1]))
    return m


def run(df: pd.DataFrame, n_splits: int = 5, test_days: int = 14) -> pd.DataFrame:
    daily = pp.add_features(pp.daily_sales(df))
    rows = []
    for item, g in daily.groupby("item"):
        g = g.sort_values("date").reset_index(drop=True)
        if len(g) < tr.MIN_DAYS + test_days:
            continue
        cv = TimeSeriesSplit(n_splits=n_splits, test_size=test_days)
        names = ["baseline (last 7 days)", "OLS"] + [f"Ridge alpha={a:g}" for a in ALPHAS]
        scores = {n: {"train": [], "test": []} for n in names}
        for tri, tei in cv.split(g):
            a, b = g.iloc[tri], g.iloc[tei]
            if len(a) < tr.MIN_DAYS:
                continue
            base = a["units"].tail(7).mean()
            scores[names[0]]["train"].append(np.nan)
            scores[names[0]]["test"].append(float(np.abs(b["units"] - base).mean()))
            for n in names[1:]:
                m = build(n).fit(a[FEATURES], a["units"])
                scores[n]["train"].append(float(np.abs(a["units"] - np.clip(m.predict(a[FEATURES]), 0, None)).mean()))
                scores[n]["test"].append(float(np.abs(b["units"] - np.clip(m.predict(b[FEATURES]), 0, None)).mean()))
        for n in names:
            trn, tst = np.nanmean(scores[n]["train"]) if n != names[0] else np.nan, np.mean(scores[n]["test"])
            rows.append({"item": item, "model": n, "folds": len(scores[n]["test"]),
                         "train_mae": round(float(trn), 3) if not np.isnan(trn) else np.nan,
                         "test_mae": round(float(tst), 3),
                         "gap": round(float(tst - trn), 3) if not np.isnan(trn) else np.nan})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=None)
    args = ap.parse_args()
    df = pp.load_ledger(args.data or pp.find_data(ROOT))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = run(df)
    path = ROOT / "results" / "tables" / "experiments.csv"
    out.to_csv(path, index=False)
    print(out.to_string(index=False))
    print("Yazıldı:", path)


if __name__ == "__main__":
    main()
