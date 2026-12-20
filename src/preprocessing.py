"""Trackify: dəftər (ledger) CSV faylını oxumaq, təmizləmək və hesablamaq.

Trackify tətbiqindən "CSV" düyməsi ilə yüklənən fayl bu sütunlara malikdir:
tarix, növ, məhsul/xərc, say, məbləğ, qeyd
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

COL_MAP = {
    "tarix": "date", "növ": "type", "nov": "type",
    "məhsul/xərc": "item", "mehsul/xerc": "item",
    "say": "qty", "məbləğ": "amount", "mebleg": "amount", "qeyd": "note",
}
TYPE_MAP = {
    "satış": "sale", "satis": "sale", "sale": "sale",
    "xərc": "expense", "xerc": "expense", "expense": "expense",
    "hazırlanıb": "production", "hazirlanib": "production", "production": "production",
}


def _norm(value) -> str:
    return str(value).strip().lower()


def find_data(root: Path) -> Path:
    """Əvvəl sizin data/trackify.csv faylınızı, yoxdursa nümunə faylı seçir."""
    for name in ("trackify.csv", "sample_ledger.csv"):
        path = Path(root) / "data" / name
        if path.exists():
            return path
    raise FileNotFoundError("data/ qovluğunda trackify.csv və ya sample_ledger.csv tapılmadı")


def load_ledger(path) -> pd.DataFrame:
    """CSV-ni oxuyur, sütunları ingiliscəyə çevirir və səhv sətirləri atır."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [COL_MAP.get(_norm(c), _norm(c)) for c in df.columns]
    missing = {"date", "type", "item", "amount"} - set(df.columns)
    if missing:
        raise ValueError(f"CSV-də bu sütunlar yoxdur: {sorted(missing)}")
    if "qty" not in df:
        df["qty"] = np.nan
    if "note" not in df:
        df["note"] = ""
    df["type"] = df["type"].map(lambda v: TYPE_MAP.get(_norm(v)))
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["qty"] = pd.to_numeric(df["qty"], errors="coerce")
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df["item"] = df["item"].fillna("").astype(str).str.strip().str.lower()
    bad = df["type"].isna() | df["date"].isna() | df["amount"].isna() | (df["amount"] < 0)
    out = (df.loc[~bad, ["date", "type", "item", "qty", "amount", "note"]]
           .sort_values("date", kind="stable").reset_index(drop=True))
    out.attrs["dropped"] = int(bad.sum())
    return out


def monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aylıq gəlir (satış), xərc və xalis nəticə. Sabit düstur: gəlir - xərc."""
    month = df["date"].dt.to_period("M").astype(str).rename("month")
    t = df.pivot_table(index=month, columns="type", values="amount", aggfunc="sum", fill_value=0.0)
    for col in ("sale", "expense"):
        if col not in t:
            t[col] = 0.0
    t = t.rename(columns={"sale": "income"})
    t["net"] = t["income"] - t["expense"]
    return t[["income", "expense", "net"]].round(2)


def unit_costs(df: pd.DataFrame) -> pd.Series:
    """Hər məhsulun 1 vahidinin maya dəyəri = hazırlanan partiyaların cəmi xərci / cəmi say."""
    p = df[df["type"] == "production"]
    g = p.groupby("item").agg(cost=("amount", "sum"), made=("qty", "sum"))
    g = g[g["made"] > 0]
    return (g["cost"] / g["made"]).round(4).rename("unit_cost")


def daily_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Hər məhsul üçün gündəlik satış sayı və gəliri (satış olmayan günlər 0)."""
    s = df[df["type"] == "sale"].copy()
    s["qty"] = s["qty"].fillna(0)
    s["day"] = s["date"].dt.normalize()
    d = s.groupby(["item", "day"], as_index=False).agg(units=("qty", "sum"), revenue=("amount", "sum"))
    if d.empty:
        return pd.DataFrame(columns=["date", "item", "units", "revenue"])
    last = d["day"].max()
    parts = []
    for item, g in d.groupby("item"):
        idx = pd.date_range(g["day"].min(), last, freq="D")
        g = g.set_index("day")[["units", "revenue"]].reindex(idx, fill_value=0.0)
        g = g.rename_axis("date").reset_index()
        g["item"] = item
        parts.append(g)
    return pd.concat(parts, ignore_index=True)[["date", "item", "units", "revenue"]]


def add_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Həftənin günü (dow) və məhsulun ilk satışından keçən gün sayı (t)."""
    d = daily.copy()
    d["dow"] = d["date"].dt.dayofweek
    d["t"] = (d["date"] - d.groupby("item")["date"].transform("min")).dt.days
    return d


def make_demo_data(seed: int = 7, days: int = 120, end: str = "2026-12-17") -> pd.DataFrame:
    """Nümunə (süni) məlumat: evdə mürəbbə və paxlava hazırlayan sahibkar. Rəqəmlər şərtidir."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=end, periods=days, freq="D")
    rows = []
    products = {  # ad: (gündəlik baza, həftəsonu artımı, qiymət, partiya sayı, partiya xərci)
        "mürəbbə": (2.2, 1.2, 4.0, 20, 56.0),
        "paxlava": (3.5, 2.5, 2.5, 30, 45.0),
    }
    for i, day in enumerate(dates):
        for item, (base, wk, price, _, _) in products.items():
            lam = base + (wk if day.dayofweek >= 4 else 0) + 0.015 * i
            qty = int(rng.poisson(lam))
            if qty:
                rows.append((day, "Satış", item, qty, round(qty * price, 2), ""))
        if day.dayofweek == 0:
            for item, (_, _, _, n, cost) in products.items():
                rows.append((day, "Hazırlanıb", item, n, cost, "partiya"))
        if day.day == 9:
            rows.append((day, "Xərc", "internet və telefon", np.nan, 15.0, ""))
        if day.day in (3, 17):
            rows.append((day, "Xərc", "qablaşdırma", np.nan, round(float(rng.uniform(8, 20)), 2), ""))
    df = pd.DataFrame(rows, columns=["tarix", "növ", "məhsul/xərc", "say", "məbləğ", "qeyd"])
    df["tarix"] = pd.to_datetime(df["tarix"]).dt.strftime("%Y-%m-%d")
    return df


# ---------------------------------------------------------------------------
# Pul çıxışı (xərc) proqnozu üçün sabit qaydalar. Eyni qaydalar app/Trackify.html-də də var.
# ---------------------------------------------------------------------------
LOOKBACK_DAYS = 90     # son neçə günün qeydlərinə baxılır
RECURRING_CV = 0.25    # intervalların dəyişkənliyi bundan kiçikdirsə xərc "təkrarlanan" sayılır
PATTERN_COLS = ["kind", "item", "events", "total", "span_days", "recurring", "period_days",
                "typical_amount", "last_date"]


def outflow_patterns(df: pd.DataFrame, as_of=None, kind: str = "expense") -> pd.DataFrame:
    """Hər xərc maddəsi üçün nümunə: təkrarlanandır (məs. aylıq internet), yoxsa qeyri-müntəzəm?

    Təkrarlanan = ≥3 ödəniş və ödənişlər arası günlərin dəyişkənliyi (std/orta) ≤ 0.25.
    kind: "expense" (Xərc qeydləri) və ya "production" (hazırlıq/partiya xərci).
    """
    as_of = pd.Timestamp(as_of if as_of is not None else df["date"].max()).normalize()
    start = df["date"].min().normalize()
    span = int(min(LOOKBACK_DAYS, (as_of - start).days + 1))
    day = df["date"].dt.normalize()
    win = df[(df["type"] == kind) & (day <= as_of) & (day > as_of - pd.Timedelta(days=LOOKBACK_DAYS))]
    rows = []
    for item, g in win.groupby("item"):
        ev = g.groupby(g["date"].dt.normalize())["amount"].sum().sort_index()
        gaps = np.diff(ev.index.values.astype("datetime64[D]").astype("int64"))
        recurring, period = False, np.nan
        if len(ev) >= 3 and gaps.mean() > 0 and gaps.std() / gaps.mean() <= RECURRING_CV:
            recurring, period = True, max(1, int(np.floor(np.median(gaps) + 0.5)))
        rows.append({"kind": kind, "item": item or "(adsız)", "events": len(ev), "total": float(ev.sum()),
                     "span_days": span, "recurring": recurring, "period_days": period,
                     "typical_amount": float(np.median(ev.values)), "last_date": ev.index[-1]})
    return pd.DataFrame(rows, columns=PATTERN_COLS)


def expected_outflow(patterns: pd.DataFrame, as_of, horizon: int = 30) -> pd.DataFrame:
    """Növbəti `horizon` gündə gözlənilən pul çıxışı (maddələr üzrə).

    Təkrarlanan: növbəti ödəniş tarixləri (son tarix + dövr) × tipik məbləğ.
    Qeyri-müntəzəm: son dövrün gündəlik orta tempi × gün sayı.
    """
    as_of = pd.Timestamp(as_of).normalize()
    end = as_of + pd.Timedelta(days=horizon)
    rows = []
    for r in patterns.itertuples():
        if r.recurring:
            step = pd.Timedelta(days=int(r.period_days))
            nxt = r.last_date + step
            while nxt <= as_of:
                nxt += step
            count, d = 0, nxt
            while d <= end:
                count += 1
                d += step
            rows.append((r.kind, r.item, "təkrarlanan", nxt, count * r.typical_amount))
        else:
            rows.append((r.kind, r.item, "qeyri-müntəzəm", pd.NaT, r.total / r.span_days * horizon))
    out = pd.DataFrame(rows, columns=["kind", "item", "pattern", "next_due", "expected"])
    out["expected"] = out["expected"].round(2)
    return out


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    target = root / "data" / "sample_ledger.csv"
    make_demo_data().to_csv(target, index=False, encoding="utf-8-sig")
    print("Nümunə məlumat yazıldı:", target)
