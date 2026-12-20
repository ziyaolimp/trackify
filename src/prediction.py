"""Trackify: qiymət tövsiyəsi (düstur), satış proqnozu və pul çıxışı (xərc) proqnozu.

İstifadə:  python src/prediction.py [--data data/sample_ledger.csv] [--days 7]
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preprocessing as pp  # noqa: E402
import training as tr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "forecast_model.joblib"


def current_prices(df: pd.DataFrame) -> pd.Series:
    """Hər məhsulun ən son satışındakı vahid qiyməti."""
    s = df[(df["type"] == "sale") & (df["qty"] > 0)].sort_values("date")
    unit = (s["amount"] / s["qty"]).groupby(s["item"]).last()
    return unit.round(2).rename("current_price")


def recommend_prices(df: pd.DataFrame, markup: float = 0.40) -> pd.DataFrame:
    """Minimum = maya dəyəri (zərərsizlik həddi). Tövsiyə = maya + markup, 10 qəpiyə yuxarı yuvarlaqlaşdırılır."""
    cost = pp.unit_costs(df)
    price = current_prices(df)
    out = pd.DataFrame({"unit_cost": cost}).join(price)
    out["minimum"] = out["unit_cost"].round(2)
    out["recommended"] = [math.ceil(round(c * (1 + markup) * 10, 6)) / 10 for c in out["unit_cost"]]
    def status(r):
        if pd.isna(r["current_price"]):
            return "satış yoxdur"
        if r["current_price"] < r["minimum"]:
            return "zərər"
        return "tövsiyədən aşağı" if r["current_price"] < r["recommended"] else "normal"
    out["status"] = out.apply(status, axis=1)
    out["profit_per_unit"] = (out["current_price"] - out["unit_cost"]).round(2)
    return out.reset_index().rename(columns={"index": "item"})


def forecast(bundle: dict, days: int = 7) -> pd.DataFrame:
    """Növbəti `days` gün üçün gözlənilən satış sayı və gəliri."""
    rows = []
    for item, info in bundle["models"].items():
        dates = pd.date_range(info["last_date"] + pd.Timedelta(days=1), periods=days, freq="D")
        X = pd.DataFrame({"dow": dates.dayofweek, "t": (dates - info["origin"]).days})
        units = np.clip(info["model"].predict(X), 0, None)
        for d, u in zip(dates, units):
            rows.append({"date": d, "item": item, "units_pred": round(float(u), 1),
                         "revenue_pred": round(float(u) * info["price"], 2)})
    return pd.DataFrame(rows, columns=["date", "item", "units_pred", "revenue_pred"])


def forecast_outflow(bundle: dict, days: int = 30):
    """Növbəti `days` gündə nə qədər pul çıxacaq? Maddələr üzrə cədvəl + yekun (aralıqla).

    Aralıq = proqnoz ± keçmişdə yoxlamadakı orta xəta (14 günlük), günə mütənasib böyüdülür.
    Yoxlama mümkün olmayıbsa aralıq boş qalır.
    """
    parts = [pp.expected_outflow(g, bundle["as_of"], days) for _, g in bundle["patterns"].groupby("kind")]
    items = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["kind", "item", "pattern", "next_due", "expected"])
    mae = bundle["metrics"].set_index("kind")["mae_forecast"] if len(bundle["metrics"]) else pd.Series(dtype=float)
    rows = []
    for kind in ("expense", "production"):
        exp = float(items.loc[items["kind"] == kind, "expected"].sum())
        err = float(mae.get(kind, np.nan)) * days / 14 if kind in mae.index else np.nan
        rows.append({"kind": kind, "days": days, "expected": round(exp, 2),
                     "low": round(max(0.0, exp - err), 2) if not np.isnan(err) else np.nan,
                     "high": round(exp + err, 2) if not np.isnan(err) else np.nan})
    return items, pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--days", type=int, default=7, help="satış proqnozu üçün gün sayı")
    ap.add_argument("--out-days", type=int, default=30, help="pul çıxışı proqnozu üçün gün sayı")
    args = ap.parse_args()
    data = args.data or pp.find_data(ROOT)
    df = pp.load_ledger(data)
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)

    prices = recommend_prices(df)
    prices.to_csv(ROOT / "results" / "tables" / "price_recommendations.csv", index=False)
    print("\nQiymət tövsiyəsi (düstur):")
    print(prices.to_string(index=False) if len(prices) else "  Hələ «hazırladım» qeydi yoxdur, maya dəyəri hesablanmır.")

    bundle = tr.train(df)  # həmişə cari məlumatla yenidən öyrədir (sürətlidir)
    if bundle["models"]:
        tr.save(bundle, MODEL_PATH)
        fc = forecast(bundle, args.days)
        fc.to_csv(ROOT / "results" / "tables" / "forecast_next_days.csv", index=False)
        print(f"\nNövbəti {args.days} gün satış proqnozu:")
        print(fc.to_string(index=False))
    else:
        print(f"\nSatış proqnozu üçün hər məhsula ≥{tr.MIN_DAYS} günlük satış qeydi lazımdır.")

    ob = tr.fit_outflow(df)
    tr.save(ob, ROOT / "models" / "expense_model.joblib")
    items, summary = forecast_outflow(ob, args.out_days)
    items.to_csv(ROOT / "results" / "tables" / "outflow_forecast.csv", index=False)
    summary.to_csv(ROOT / "results" / "tables" / "outflow_summary.csv", index=False)
    print(f"\nNövbəti {args.out_days} gündə nə qədər pul çıxacaq (AZN):")
    print(items.to_string(index=False) if len(items) else "  Hələ xərc qeydi yoxdur.")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
