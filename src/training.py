"""Trackify: modelləri öyrədir (1) gündəlik satış proqnozu, (2) pul çıxışı (xərc) proqnozu.

Model sadədir: Ridge reqressiya, giriş = həftənin günü + zaman trendi.
Nəticə müqayisə üçün "son 7 günün orta qiyməti" bazası ilə yoxlanılır.
Qiymət və maya dəyəri isə modelsiz, sabit düsturlarla hesablanır (prediction.py).

İstifadə:  python src/training.py [--data data/sample_ledger.csv]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preprocessing as pp  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MIN_DAYS = 42  # modeli öyrətmək üçün bir məhsul üzrə ən azı bu qədər gün lazımdır


def make_model() -> Pipeline:
    prep = ColumnTransformer(
        [("dow", OneHotEncoder(categories=[list(range(7))], handle_unknown="ignore"), ["dow"])],
        remainder="passthrough",
    )
    return Pipeline([("prep", prep), ("reg", Ridge(alpha=1.0))])


def _split(g: pd.DataFrame, test_days: int):
    return g.iloc[:-test_days], g.iloc[-test_days:]


def train(df: pd.DataFrame, test_days: int = 14) -> dict:
    """Hər məhsul üçün model öyrədir. Kifayət qədər gün yoxdursa, məhsulu keçir."""
    daily = pp.add_features(pp.daily_sales(df))
    models, rows, skipped = {}, [], []
    for item, g in daily.groupby("item"):
        g = g.sort_values("date").reset_index(drop=True)
        if len(g) < MIN_DAYS:
            skipped.append(item)
            continue
        tr, te = _split(g, test_days)
        m = make_model().fit(tr[["dow", "t"]], tr["units"])
        pred = np.clip(m.predict(te[["dow", "t"]]), 0, None)
        base = np.full(len(te), tr["units"].tail(7).mean())
        mae_m = float(np.abs(te["units"] - pred).mean())
        mae_b = float(np.abs(te["units"] - base).mean())
        rows.append({"item": item, "train_days": len(tr), "test_days": len(te),
                     "mae_model": round(mae_m, 3), "mae_baseline": round(mae_b, 3),
                     "better_than_baseline": mae_m < mae_b})
        final = make_model().fit(g[["dow", "t"]], g["units"])  # son model: bütün məlumatla
        recent = g.tail(14)
        price = float(recent["revenue"].sum() / recent["units"].sum()) if recent["units"].sum() else np.nan
        models[item] = {"model": final, "origin": g["date"].min(), "last_date": g["date"].max(),
                        "price": round(price, 2)}
    metrics = pd.DataFrame(rows, columns=["item", "train_days", "test_days", "mae_model",
                                          "mae_baseline", "better_than_baseline"])
    return {"models": models, "metrics": metrics, "skipped": skipped,
            "unit_costs": pp.unit_costs(df).to_dict()}


def backtest_outflow(df: pd.DataFrame, kind: str = "expense", horizon: int = 14,
                     step: int = 7, min_hist: int = 45) -> pd.DataFrame:
    """Keçmişdə yoxlama: hər kəsim tarixində yalnız o günə qədər olan qeydlərlə növbəti `horizon`
    günün çıxışını proqnozlaşdırır və faktiki ilə müqayisə edir. Baza = əvvəlki `horizon` günün faktiki cəmi."""
    start, last = df["date"].min().normalize(), df["date"].max().normalize()
    d = df[df["type"] == kind]
    h = pd.Timedelta(days=horizon)
    cut, rows = start + pd.Timedelta(days=min_hist - 1), []
    while cut + h <= last:
        pat = pp.outflow_patterns(df, cut, kind)
        fc = pp.expected_outflow(pat, cut, horizon)["expected"].sum() if len(pat) else 0.0
        act = d[(d["date"] > cut) & (d["date"] <= cut + h)]["amount"].sum()
        prev = d[(d["date"] > cut - h) & (d["date"] <= cut)]["amount"].sum()
        rows.append({"kind": kind, "cutoff": cut, "forecast": round(float(fc), 2),
                     "actual": round(float(act), 2), "baseline_prev": round(float(prev), 2)})
        cut += pd.Timedelta(days=step)
    return pd.DataFrame(rows, columns=["kind", "cutoff", "forecast", "actual", "baseline_prev"])


def fit_outflow(df: pd.DataFrame, horizon: int = 14) -> dict:
    """Pul çıxışı modeli: nümunələri (təkrarlanan/qeyri-müntəzəm) çıxarır və keçmişdə yoxlayır."""
    as_of = df["date"].max().normalize()
    pats, tests, rows = [], [], []
    for kind in ("expense", "production"):
        pats.append(pp.outflow_patterns(df, as_of, kind))
        bt = backtest_outflow(df, kind, horizon)
        tests.append(bt)
        if len(bt):
            rows.append({"kind": kind, "n_tests": len(bt), "horizon_days": horizon,
                         "mae_forecast": round(float((bt["forecast"] - bt["actual"]).abs().mean()), 2),
                         "mae_baseline": round(float((bt["baseline_prev"] - bt["actual"]).abs().mean()), 2)})
    metrics = pd.DataFrame(rows, columns=["kind", "n_tests", "horizon_days", "mae_forecast", "mae_baseline"])
    if len(metrics):
        metrics["not_worse_than_baseline"] = metrics["mae_forecast"] <= metrics["mae_baseline"]
    return {"as_of": as_of, "patterns": pd.concat(pats, ignore_index=True),
            "backtest": pd.concat(tests, ignore_index=True), "metrics": metrics}


def save(bundle: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load(path: Path) -> dict:
    return joblib.load(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=None, help="CSV faylı (susmaya görə data/trackify.csv və ya nümunə)")
    args = ap.parse_args()
    data = args.data or pp.find_data(ROOT)
    df = pp.load_ledger(data)
    print(f"Məlumat: {data.name}, {len(df)} qeyd, atılan səhv sətir: {df.attrs.get('dropped', 0)}")
    tables = ROOT / "results" / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    print("\n[1] Satış proqnozu modeli")
    bundle = train(df)
    if bundle["skipped"]:
        print(f"  Kifayət qədər gün yoxdur (≥{MIN_DAYS}), keçildi:", ", ".join(bundle["skipped"]))
    if bundle["models"]:
        bundle["metrics"].to_csv(tables / "metrics.csv", index=False)
        save(bundle, ROOT / "models" / "forecast_model.joblib")
        print(bundle["metrics"].to_string(index=False))
    else:
        print("  Heç bir məhsul üçün model öyrədilmədi (məlumat azdır).")

    print("\n[2] Pul çıxışı (xərc) modeli")
    out = fit_outflow(df)
    out["backtest"].to_csv(tables / "outflow_backtest.csv", index=False)
    out["metrics"].to_csv(tables / "outflow_metrics.csv", index=False)
    save(out, ROOT / "models" / "expense_model.joblib")
    print(out["patterns"].to_string(index=False) if len(out["patterns"]) else "  Hələ xərc qeydi yoxdur.")
    if len(out["metrics"]):
        print(out["metrics"].to_string(index=False))
    else:
        print("  Keçmişdə yoxlamaq üçün ən azı ~2 aylıq qeyd lazımdır, ona görə dəqiqlik ölçülmədi.")
    print("\nModellər yadda saxlanıldı: models/")


if __name__ == "__main__":
    main()
