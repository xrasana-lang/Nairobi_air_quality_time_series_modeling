"""Run the full wrangle → lag → evaluate path on synthetic data (no MongoDB needed).

The real ``nairobi.parquet`` is course material and is not committed, so a
fresh clone cannot run the notebooks. This demo exercises the *same* code
path the notebooks use — ``records_to_frame()`` (the core of
``wrangle_data()``), ``add_lag_features()``, a chronological 80/20 split,
a persistence baseline, and lag-feature linear regression — on synthetic
hourly PM2.5 documents with the same schema (``timestamp`` / ``value`` /
``value_type`` / ``sensor_id``).

It is a smoke test of the workflow, **not** a result: the synthetic series
is generated with known autocorrelation, so its metrics say nothing about
the real Nairobi data. Real results live in the notebooks and README.

Usage (from the repo root):
    uv run python src/demo_synthetic.py
    uv run python src/demo_synthetic.py --seed 7 --hours 2000
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: save the chart instead of showing it
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from mongo_wrangle import LAG_FEATURES, add_lag_features, records_to_frame

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIGURE = ROOT / "reports" / "figures" / "demo_synthetic_forecast.png"
SENSORS = [f"nairobi_{i:03d}" for i in range(1, 11)]


def make_synthetic_documents(hours=3000, seed=42):
    """Generate synthetic hourly PM2.5 documents shaped like the MongoDB collection.

    The series combines a daily cycle, slow drift, per-sensor offsets, and
    AR(1) noise — enough structure for lag features to beat the persistence
    baseline, which is all this demo needs to prove the path works.
    """
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2024-01-01", periods=hours, freq="h")
    hour_of_day = timestamps.hour.to_numpy()
    daily = 12 * np.sin(2 * np.pi * (hour_of_day - 6) / 24)
    drift = np.linspace(0, 6, hours)

    noise = np.empty(hours)
    eps = rng.normal(0, 6, hours)
    for i in range(hours):
        noise[i] = eps[i] if i == 0 else 0.65 * noise[i - 1] + eps[i]

    sensor_offsets = {s: rng.normal(0, 4) for s in SENSORS}
    sensors = rng.choice(SENSORS, size=hours)
    values = 38 + daily + drift + noise + np.array([sensor_offsets[s] for s in sensors])
    values = np.clip(values, 1, None).round(2)

    return [
        {
            "timestamp": ts.to_pydatetime(),
            "value": float(v),
            "value_type": "P2",
            "sensor_id": s,
        }
        for ts, v, s in zip(timestamps, values, sensors, strict=True)
    ]


def evaluate(frame, lags=LAG_FEATURES, test_fraction=0.2):
    """Chronological split + persistence vs multi-lag regression, as in notebook 3.2."""
    modelling = add_lag_features(frame, lags=lags)
    split = int(len(modelling) * (1 - test_fraction))
    train, test = modelling.iloc[:split], modelling.iloc[split:]

    features = [f"lag_{lag}" for lag in lags]
    model = LinearRegression().fit(train[features], train["pm25"])
    y_pred = model.predict(test[features])
    y_pred_baseline = test["lag_1"].to_numpy()

    def metrics(y_true, y_hat):
        return {
            "MAE": mean_absolute_error(y_true, y_hat),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_hat))),
            "R2": r2_score(y_true, y_hat),
        }

    results = pd.DataFrame(
        [
            {"Model": "Persistence baseline", **metrics(test["pm25"], y_pred_baseline)},
            {"Model": f"Linear regression, lags {', '.join(map(str, lags))}", **metrics(test["pm25"], y_pred)},
        ]
    )
    predictions = pd.DataFrame(
        {"actual": test["pm25"].to_numpy(), "baseline": y_pred_baseline, "model": y_pred},
        index=test.index,
    )
    return results, predictions


def save_forecast_chart(predictions, path=DEFAULT_FIGURE, window=168):
    """Save actual vs persistence vs model for the first ``window`` test hours."""
    sample = predictions.iloc[:window]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(sample.index, sample["actual"], label="Actual PM2.5", linewidth=1.2)
    ax.plot(sample.index, sample["baseline"], label="Persistence baseline (lag 1)", linewidth=1.0)
    ax.plot(sample.index, sample["model"], label="Multi-lag regression", linewidth=1.0)
    ax.set_title("Synthetic demo — first week of test period (not real Nairobi data)")
    ax.set_ylabel("PM2.5")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hours", type=int, default=3000, help="synthetic hourly documents to generate")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--figure", default=str(DEFAULT_FIGURE))
    args = parser.parse_args()

    documents = make_synthetic_documents(hours=args.hours, seed=args.seed)
    # Same transformation wrangle_data() applies to MongoDB documents.
    frame = records_to_frame(documents)
    results, predictions = evaluate(frame)
    figure = save_forecast_chart(predictions, Path(args.figure))

    print(f"Synthetic documents: {len(documents):,} ({frame.index.min()} to {frame.index.max()})")
    print(f"Index timezone: {frame.index.tz} | sorted: {frame.index.is_monotonic_increasing}")
    print(results.round(4).to_string(index=False))
    print(f"\nChart saved to {figure.relative_to(ROOT)}")
    print("Note: synthetic data — metrics demonstrate the workflow only, not real-data performance.")


if __name__ == "__main__":
    main()
