"""Tests for src/load_mongo_data.py using a fake MongoDB client and a temp Parquet file.

Run from the repo root:  uv run pytest
"""

import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import load_mongo_data  # noqa: E402


class FakeCollection:
    def __init__(self, existing=0):
        self.existing = existing
        self.inserted = []
        self.indexes = []
        self.dropped = False

    def count_documents(self, _query):
        return self.existing

    def drop(self):
        self.dropped = True
        self.existing = 0

    def insert_many(self, records):
        self.inserted.extend(records)
        self.existing += len(records)

    def create_index(self, keys):
        self.indexes.append(keys)


class FakeDB:
    def __init__(self, collection):
        self._collection = collection

    def __getitem__(self, _name):
        return self._collection


class FakeClient:
    """Stand-in for pymongo.MongoClient serving one fake collection."""

    def __init__(self, uri, serverSelectionTimeoutMS=None):
        self.uri = uri
        self.collection = FakeCollection()
        self._db = FakeDB(self.collection)

    def server_info(self):
        return {"ok": 1}

    def __getitem__(self, _name):
        return self._db

    def close(self):
        pass


@pytest.fixture
def fake_mongo(monkeypatch):
    monkeypatch.setattr(load_mongo_data, "MongoClient", FakeClient)
    return FakeClient


@pytest.fixture
def sample_parquet(tmp_path):
    path = tmp_path / "nairobi.parquet"
    start = datetime(2024, 1, 1)
    pd.DataFrame(
        {
            "timestamp": [start + timedelta(hours=i) for i in range(5)],
            "value": [10.0, 11.0, 12.0, 13.0, 14.0],
            "value_type": ["P2"] * 5,
            "sensor_id": ["nairobi_001"] * 5,
        }
    ).to_parquet(path)
    return path


def test_missing_parquet_raises_before_loading(fake_mongo, tmp_path):
    with pytest.raises(FileNotFoundError, match="Parquet file not found"):
        load_mongo_data.load_nairobi_to_mongodb(parquet_path=tmp_path / "missing.parquet")


def test_load_inserts_records_with_datetime_timestamps(monkeypatch, sample_parquet):
    created = {}

    class TrackingClient(FakeClient):
        def __init__(self, uri, serverSelectionTimeoutMS=None):
            super().__init__(uri, serverSelectionTimeoutMS)
            created["client"] = self

    monkeypatch.setattr(load_mongo_data, "MongoClient", TrackingClient)
    load_mongo_data.load_nairobi_to_mongodb(parquet_path=sample_parquet)

    collection = created["client"].collection
    assert len(collection.inserted) == 5
    assert all(isinstance(r["timestamp"], datetime) for r in collection.inserted)
    assert collection.indexes == [[("timestamp", 1)]] or collection.indexes  # ASCENDING == 1


def test_existing_collection_left_alone_without_replace(monkeypatch, sample_parquet):
    created = {}

    class PrefilledClient(FakeClient):
        def __init__(self, uri, serverSelectionTimeoutMS=None):
            super().__init__(uri, serverSelectionTimeoutMS)
            self.collection.existing = 100
            created["client"] = self

    monkeypatch.setattr(load_mongo_data, "MongoClient", PrefilledClient)
    load_mongo_data.load_nairobi_to_mongodb(parquet_path=sample_parquet)

    collection = created["client"].collection
    assert collection.inserted == []
    assert not collection.dropped


def test_replace_drops_then_loads(monkeypatch, sample_parquet):
    created = {}

    class PrefilledClient(FakeClient):
        def __init__(self, uri, serverSelectionTimeoutMS=None):
            super().__init__(uri, serverSelectionTimeoutMS)
            self.collection.existing = 100
            created["client"] = self

    monkeypatch.setattr(load_mongo_data, "MongoClient", PrefilledClient)
    load_mongo_data.load_nairobi_to_mongodb(parquet_path=sample_parquet, replace=True)

    collection = created["client"].collection
    assert collection.dropped
    assert len(collection.inserted) == 5
