"""Wrangling helpers for the Nairobi air-quality data stored in MongoDB."""

import os

import pandas as pd
from pymongo import MongoClient

LAG_FEATURES = (1, 2, 3, 7)


def records_to_frame(records):
    """Convert raw PM2.5 documents to a clean, time-indexed DataFrame.

    This is the shared core of :func:`wrangle_data`: it sorts by timestamp,
    treats the stored timezone-naive timestamps as UTC, converts them to
    ``Africa/Nairobi``, indexes by timestamp, drops missing values, and
    renames ``value`` to ``pm25``. It lives separately so the same
    transformation can be unit-tested (and demoed) without a live MongoDB.

    Parameters
    ----------
    records : iterable of mapping
        Documents with ``timestamp`` and ``value`` keys, as returned by
        ``collection.find(...)`` with the projection used in
        :func:`wrangle_data`.

    Returns
    -------
    pd.DataFrame
        One column, ``pm25``, indexed by a timezone-aware (Africa/Nairobi)
        ``timestamp`` index sorted ascending, with no missing values.

    Raises
    ------
    ValueError
        If ``records`` is empty.
    """
    records = list(records)
    if not records:
        raise ValueError("No records to convert: expected PM2.5 documents with 'timestamp' and 'value'")

    return (
        # Keep only the projected fields, so extra document keys
        # (e.g. value_type, sensor_id) never leak into the result.
        pd.DataFrame(records)[["timestamp", "value"]]
        .assign(
            timestamp=lambda x: pd.to_datetime(x["timestamp"])
            .dt.tz_localize("UTC")
            .dt.tz_convert("Africa/Nairobi")
        )
        .set_index("timestamp")
        .dropna()
        .sort_index()
        .rename(columns={"value": "pm25"})
    )


def add_lag_features(frame, lags=LAG_FEATURES, target="pm25"):
    """Return a copy of ``frame`` with lag columns for ``target``.

    Creates ``lag_<k>`` columns (one-hour steps, matching the hourly
    series) and drops the leading rows that have missing lag values, so
    the result is modelling-ready. This mirrors the lag creation in
    ``notebooks/3.2_linear_regression_lags.ipynb``.

    Parameters
    ----------
    frame : pd.DataFrame
        Time-indexed frame containing ``target``.
    lags : iterable of int
        Lag lengths in hours (default 1, 2, 3, 7).
    target : str
        Column to lag (default ``"pm25"``).

    Returns
    -------
    pd.DataFrame
        Copy of ``frame`` with ``lag_<k>`` columns added and rows with
        any missing lag value removed.
    """
    out = frame.copy()
    for lag in lags:
        out[f"lag_{lag}"] = out[target].shift(lag)
    return out.dropna()


def wrangle_data(db="air-quality", collection="nairobi", host=None, port=27017, sensor_id=None):
    """Retrieve PM2.5 readings from MongoDB as a clean, time-indexed DataFrame.

    Parameters
    ----------
    db, collection : str
        MongoDB database and collection names.
    host : str, optional
        MongoDB host. Defaults to the MONGO_HOST environment variable, then "localhost".
    port : int
        MongoDB port (default 27017).
    sensor_id : str, optional
        If given, return only this sensor's readings; otherwise all sensors.

    Returns
    -------
    pd.DataFrame
        One column, ``pm25``, indexed by a timezone-aware (Africa/Nairobi)
        ``timestamp`` index sorted ascending, with no missing values.
        Stored timestamps are assumed to be UTC.

    Raises
    ------
    ValueError
        If no PM2.5 documents match the query.
    """
    host = host or os.environ.get("MONGO_HOST", "localhost")
    query = {"value_type": "P2"}
    if sensor_id is not None:
        query["sensor_id"] = sensor_id

    client = MongoClient(f"mongodb://{host}:{port}", serverSelectionTimeoutMS=3000)
    try:
        records = list(
            client[db][collection]
            .find(query, projection={"timestamp": 1, "value": 1, "_id": 0})
            .sort("timestamp", 1)
        )
    finally:
        client.close()

    if not records:
        raise ValueError(f"No PM2.5 documents found in {db}.{collection} for query {query}")

    return records_to_frame(records)
