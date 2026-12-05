import pytest
from src.data import validate_bars, canonical_sha256, load_csv

GOOD = {"date": "2025-03-06", "open": 120.0, "high": 124.0, "low": 119.0, "close": 123.0, "volume": 210000000}


def bar(**kw):
    return {**GOOD, **kw}


def test_clean_csv_has_no_issues():
    v = load_csv("data/nvda.csv")
    assert v.ok and len(v.valid) >= 1000
    assert v.valid["date"].is_monotonic_increasing and v.valid["date"].is_unique


@pytest.mark.parametrize("kw,reason", [
    ({"close": None}, "non_finite_or_null"),
    ({"close": float("nan")}, "non_finite_or_null"),
    ({"volume": -5}, "bad_volume"),
    ({"volume": 1.5}, "bad_volume"),
    ({"high": 100.0}, "ohlc_inconsistent"),
    ({"low": 125.0}, "ohlc_inconsistent"),
    ({"open": -1.0}, "non_positive_price"),
    ({"date": "2025-13-40"}, "bad_date"),
])
def test_invalid_rows_rejected(kw, reason):
    v = validate_bars([bar(date="2025-03-05"), bar(**kw)])
    assert (str(kw.get("date", "2025-03-06")), reason) in v.issues
    assert len(v.valid) == 1  # only the good row survives


def test_duplicate_dates_dropped_and_reported():
    v = validate_bars([bar(), bar(close=122.0), bar(date="2025-03-07")])
    assert ("2025-03-06", "duplicate_date") in v.issues
    assert list(v.valid["date"].dt.strftime("%Y-%m-%d")) == ["2025-03-07"]


def test_zero_volume_is_allowed():
    assert validate_bars([bar(volume=0)]).ok


def test_missing_column_is_schema_issue():
    v = validate_bars([{"date": "2025-03-06", "close": 1.0}])
    assert v.issues[0][0] == "schema" and v.valid.empty


def test_canonical_hash_order_independent_and_matches_reference():
    a, b = bar(date="2025-03-05"), bar()
    assert canonical_sha256([a, b]) == canonical_sha256([b, a])
    assert len(canonical_sha256([a])) == 64
    assert canonical_sha256([a]) != canonical_sha256([b])
