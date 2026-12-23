"""Tests for the MongoDB wrangling helpers and the synthetic demo path.

Run from the repo root:  uv run pytest
"""

import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import demo_synthetic  # noqa: E402
import mongo_wrangle  # noqa: E402
from mongo_wrangle import add_lag_features, records_to_frame, wrangle_data  # noqa: E402

START = datetime(2024, 1, 1, 0, 0)  # stored timestamps are timezone-naive UTC


def make_records(n=10, start=START, value_type="P2", sensor_id="nairobi_001"):
    return [
        {
            "timestamp": start + timedelta(hours=i),
            "value": float(10 + i),
            "value_type": value_type,
            "sensor_id": sensor_id,
        }
        for i in range(n)
    ]


def hourly_frame(n=24):
    records = make_records(n)
    return records_to_frame(records)


# --------------------------------------------------------------------------
# records_to_frame: the shared core of wrangle_data()
# --------------------------------------------------------------------------


def test_records_to_frame_sorts_and_indexes():
    records = make_records(5)
    shuffled = [records[3], records[0], records[4], records[1], records[2]]
    frame = records_to_frame(shuffled)

    assert list(frame.columns) == ["pm25"]
    assert frame.index.is_monotonic_increasing
    assert list(frame["pm25"]) == [10.0, 11.0, 12.0, 13.0, 14.0]


def test_records_to_frame_converts_timezone_to_nairobi():
    frame = records_to_frame(make_records(3))

    assert str(frame.index.tz) == "Africa/Nairobi"
    # 2024-01-01 00:00 UTC is 03:00 in Nairobi (UTC+3, no DST).
    assert frame.index[0] == pd.Timestamp("2024-01-01 03:00", tz="Africa/Nairobi")


def test_records_to_frame_drops_missing_values():
    records = make_records(4)
    records[1]["value"] = None
    frame = records_to_frame(records)

    assert frame["pm25"].notna().all()
    assert len(frame) == 3


def test_records_to_frame_empty_raises():
    with pytest.raises(ValueError, match="No records"):
        records_to_frame([])


# --------------------------------------------------------------------------
# wrangle_data(): query construction + MongoDB plumbing (fake client)
# --------------------------------------------------------------------------


class FakeCursor(list):
    def sort(self, *_args):
        return self


class FakeCollection:
    def __init__(self, records):
        self._records = records
        self.last_query = None

    def find(self, query, projection=None):
        self.last_query = query
        return FakeCursor(self._records)


class FakeDB:
    def __init__(self, collection):
        self._collection = collection

    def __getitem__(self, _name):
        return self._collection


class FakeClient:
    """Stand-in for pymongo.MongoClient; captures the URI and serves fake docs."""

    instances = []

    def __init__(self, uri, serverSelectionTimeoutMS=None):
        self.uri = uri
        self.closed = False
        FakeClient.instances.append(self)
        self._db = FakeDB(FakeCollection(make_records(4)))

    def __getitem__(self, _name):
        return self._db

    def close(self):
        self.closed = True


@pytest.fixture
def fake_mongo(monkeypatch):
    FakeClient.instances.clear()
    monkeypatch.setattr(mongo_wrangle, "MongoClient", FakeClient)
    return FakeClient


def test_wrangle_data_queries_pm25_and_uses_env_host(fake_mongo, monkeypatch):
    monkeypatch.setenv("MONGO_HOST", "mongo.example.test")
    frame = wrangle_data()

    client = FakeClient.instances[0]
    assert client.uri == "mongodb://mongo.example.test:27017"
    assert client.closed  # connection is always closed, even on success
    assert list(frame.columns) == ["pm25"]
    assert str(frame.index.tz) == "Africa/Nairobi"


def test_wrangle_data_sensor_filter_adds_to_query(fake_mongo):
    wrangle_data(sensor_id="nairobi_007")
    collection = FakeClient.instances[0]._db._collection
    assert collection.last_query == {"value_type": "P2", "sensor_id": "nairobi_007"}


def test_wrangle_data_empty_result_raises(fake_mongo, monkeypatch):
    class EmptyClient(FakeClient):
        def __init__(self, uri, serverSelectionTimeoutMS=None):
            super().__init__(uri, serverSelectionTimeoutMS)
            self._db = FakeDB(FakeCollection([]))

    monkeypatch.setattr(mongo_wrangle, "MongoClient", EmptyClient)
    with pytest.raises(ValueError, match="No PM2.5 documents"):
        wrangle_data()


# --------------------------------------------------------------------------
# add_lag_features()
# --------------------------------------------------------------------------


def test_add_lag_features_values_and_row_count():
    frame = hourly_frame(24)
    modelled = add_lag_features(frame)

    assert {"lag_1", "lag_2", "lag_3", "lag_7"} <= set(modelled.columns)
    assert len(modelled) == 24 - 7  # leading rows with incomplete lags dropped
    assert modelled["pm25"].notna().all()
    # First kept row is hour 7 (value 17); lag_7 must equal the first value.
    assert modelled.iloc[0]["lag_7"] == frame.iloc[0]["pm25"]
    assert modelled.iloc[0]["lag_1"] == frame.iloc[6]["pm25"]


def test_add_lag_features_does_not_mutate_input():
    frame = hourly_frame(12)
    add_lag_features(frame)
    assert list(frame.columns) == ["pm25"]


def test_add_lag_features_custom_lags():
    modelled = add_lag_features(hourly_frame(10), lags=(1, 24 - 9))
    assert "lag_15" in modelled.columns


# --------------------------------------------------------------------------
# Synthetic demo path (same code the demo script runs)
# --------------------------------------------------------------------------


def test_synthetic_documents_shape_and_schema():
    documents = demo_synthetic.make_synthetic_documents(hours=48, seed=1)

    assert len(documents) == 48
    assert all(d["value_type"] == "P2" for d in documents)
    assert all(d["value"] > 0 for d in documents)
    assert {d["sensor_id"] for d in documents} <= set(demo_synthetic.SENSORS)


def test_demo_evaluate_returns_finite_metrics():
    frame = records_to_frame(demo_synthetic.make_synthetic_documents(hours=500, seed=3))
    results, predictions = demo_synthetic.evaluate(frame)

    assert set(results["Model"]) == {
        "Persistence baseline",
        "Linear regression, lags 1, 2, 3, 7",
    }
    assert results[["MAE", "RMSE", "R2"]].notna().all().all()
    assert len(predictions) > 0
    # On synthetic autocorrelated data the lag model should not be wildly
    # worse than persistence; this guards the demo path end to end.
    model_mae = results.loc[results["Model"].str.startswith("Linear"), "MAE"].iloc[0]
    baseline_mae = results.loc[results["Model"] == "Persistence baseline", "MAE"].iloc[0]
    assert model_mae < baseline_mae * 1.5
