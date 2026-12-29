"""Training script for the NYC Airbnb room-type Random Forest classifier."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PowerTransformer, StandardScaler

BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "nyc_airbnb_clean.csv.gz"
MODEL_PATH = BASE / "model_pipeline.pkl"

NUM_COLUMNS = [
    "price",
    "minimum_nights",
    "number_of_reviews",
    "reviews_per_month",
    "calculated_host_listings_count",
    "availability_365",
]
CAT_COLUMNS = ["neighbourhood_group", "neighbourhood"]


def train_and_save(output_path: Path = MODEL_PATH) -> Path:
    """Train the preprocessing + Random Forest pipeline and persist it with joblib."""
    df = pd.read_csv(DATA_PATH)
    df["reviews_per_month"] = df["reviews_per_month"].fillna(0)
    df["price"] = df["price"].clip(upper=df["price"].quantile(0.99))
    df["minimum_nights"] = df["minimum_nights"].clip(
        upper=df["minimum_nights"].quantile(0.99)
    )

    X = df.drop(columns=["room_type"])
    y = df["room_type"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.33, random_state=42, stratify=y
    )

    num_pipeline = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("skewness", PowerTransformer(method="yeo-johnson")),
            ("scale", StandardScaler()),
        ]
    )
    cat_pipeline = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    # Preserve step name "preprocesser" so main.py's encoder lookup stays compatible.
    preprocesser = ColumnTransformer(
        transformers=[
            ("numerical", num_pipeline, NUM_COLUMNS),
            ("categorical", cat_pipeline, CAT_COLUMNS),
        ]
    )

    pipe = Pipeline(
        steps=[
            ("preprocesser", preprocesser),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=150,
                    min_samples_split=5,
                    max_depth=None,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    print(f"Test Accuracy: {acc:.4f} | Macro F1: {macro_f1:.4f}")

    joblib.dump(pipe, output_path, compress=3)
    print(f"Saved trained model to {output_path} ({output_path.stat().st_size:,} bytes)")
    return output_path


if __name__ == "__main__":
    train_and_save()
