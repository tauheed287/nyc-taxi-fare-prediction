"""New York City taxi fare prediction (B.Tech project, Aligarh Muslim University, 2018-19).

Train, evaluate and save three models (linear regression, random forest, XGBoost):
    python prediction3.py --rows 500000

The Flask app (server2.py) then loads a saved model through the TaxiFareModel class.
"""

import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

DATA_PATH = os.path.join("data", "train.csv")
MODEL_DIR = "models"

# Rough bounding box around New York City, used to drop impossible coordinates.
NYC_BOUNDS = {"lon_min": -74.3, "lon_max": -72.9, "lat_min": 40.5, "lat_max": 41.8}

COLUMNS = ["fare_amount", "pickup_datetime", "pickup_longitude", "pickup_latitude",
           "dropoff_longitude", "dropoff_latitude", "passenger_count"]

FEATURES = (["passenger_count", "pickup_longitude", "pickup_latitude", "dropoff_longitude",
             "dropoff_latitude", "trip_distance", "abs_longitude_diff", "abs_latitude_diff",
             "hour", "day", "month", "year"]
            + [f"weekday_{d}" for d in range(1, 7)])   # weekday_0 (Monday) dropped: dummy variable trap


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance between two points in kilometres."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def add_features(df):
    """Time, distance and coordinate-difference features."""
    df = df.copy()
    for col in ["pickup_longitude", "pickup_latitude", "dropoff_longitude", "dropoff_latitude",
                "passenger_count"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Accepts both the dataset format ("2012-04-21 04:30:42 UTC") and web-form input ("2012-04-21T04:30").
    dt = pd.to_datetime(df["pickup_datetime"].astype(str).str.replace(" UTC", "", regex=False),
                        errors="coerce")
    df["hour"] = dt.dt.hour
    df["day"] = dt.dt.day
    df["month"] = dt.dt.month
    df["year"] = dt.dt.year
    for d in range(1, 7):
        df[f"weekday_{d}"] = (dt.dt.dayofweek == d).astype(int)

    df["abs_longitude_diff"] = (df["pickup_longitude"] - df["dropoff_longitude"]).abs()
    df["abs_latitude_diff"] = (df["pickup_latitude"] - df["dropoff_latitude"]).abs()
    df["trip_distance"] = haversine_km(df["pickup_latitude"], df["pickup_longitude"],
                                       df["dropoff_latitude"], df["dropoff_longitude"])
    return df


def clean(df):
    """Remove missing values, impossible fares, passenger counts and coordinates."""
    df = df.dropna(subset=COLUMNS + ["hour"])
    df = df[(df["fare_amount"] > 0) & (df["fare_amount"] < 500)]
    df = df[df["passenger_count"].between(1, 6)]
    b = NYC_BOUNDS
    for prefix in ("pickup", "dropoff"):
        df = df[df[f"{prefix}_longitude"].between(b["lon_min"], b["lon_max"])
                & df[f"{prefix}_latitude"].between(b["lat_min"], b["lat_max"])]
    return df[df["trip_distance"] > 0]


def train(rows, test_size=0.2, seed=42):
    """Train the three models on the first `rows` trips and report test RMSE in dollars."""
    df = pd.read_csv(DATA_PATH, nrows=rows, usecols=COLUMNS)
    df = clean(add_features(df))
    print(f"{len(df):,} trips after cleaning (from the first {rows:,} rows)")

    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df["fare_amount"], test_size=test_size, random_state=seed)

    models = {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(n_estimators=100, max_depth=20, min_samples_leaf=5,
                                               n_jobs=-1, random_state=seed),
        "xgboost": XGBRegressor(n_estimators=500, learning_rate=0.1, max_depth=8, subsample=0.8,
                                colsample_bytree=0.8, n_jobs=-1, random_state=seed),
    }

    os.makedirs(MODEL_DIR, exist_ok=True)
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        rmse = float(np.sqrt(mean_squared_error(y_test, model.predict(X_test))))
        results[name] = round(rmse, 4)
        joblib.dump(model, os.path.join(MODEL_DIR, f"{name}.joblib"))
        print(f"{name:18s} test RMSE: ${rmse:.2f}")

    with open(os.path.join(MODEL_DIR, "results.json"), "w") as f:
        json.dump({"rows": rows, "trips_after_cleaning": len(df), "test_rmse": results}, f, indent=2)
    return results


class TaxiFareModel:
    """Loads one saved model and predicts the fare for a single trip."""

    def __init__(self, model_name="xgboost", model_dir=MODEL_DIR):
        self.model = joblib.load(os.path.join(model_dir, f"{model_name}.joblib"))

    def predict_func(self, trip):
        """`trip` is a dict or a JSON string with pickup_datetime, the four coordinates
        and passenger_count. Returns the predicted fare in dollars."""
        if isinstance(trip, str):
            trip = json.loads(trip)
        features = add_features(pd.DataFrame([trip]))[FEATURES]
        return float(self.model.predict(features)[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate taxi fare models")
    parser.add_argument("--rows", type=int, default=500_000, help="number of rows to read from train.csv")
    args = parser.parse_args()
    train(args.rows)
