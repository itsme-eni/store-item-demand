from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


def load_and_explore_data(csv_path: str) -> pd.DataFrame:
    """Load the CSV file and print beginner-friendly exploration output."""
    csv_file = Path(csv_path)
    if not csv_file.exists():
        raise FileNotFoundError(
            f"Could not find dataset at '{csv_path}'. "
            "Please place your Kaggle CSV at data/retail_sales.csv."
        )

    df = pd.read_csv(csv_file)

    print("\n=== First 5 Rows ===")
    print(df.head())

    print("\n=== Dataset Shape ===")
    print(df.shape)

    print("\n=== Column Names ===")
    print(df.columns.tolist())

    print("\n=== Missing Values Per Column ===")
    print(df.isnull().sum())

    print("\n=== Data Types ===")
    print(df.dtypes)

    print("\n=== Basic Statistics ===")
    # Keep compatibility with older/newer pandas versions.
    try:
        print(df.describe(include="all", datetime_is_numeric=True))
    except TypeError:
        print(df.describe(include="all"))

    normalized_columns = [col.strip().lower().replace(" ", "_") for col in df.columns]
    if "sales" not in normalized_columns:
        raise ValueError(
            "Target column 'sales' was not found in the dataset. "
            "Please confirm the CSV contains a sales column."
        )

    print("\nTarget column check: 'sales' exists (after standardization).")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize columns, parse dates, drop duplicates, and fill missing values."""
    cleaned = df.copy()

    cleaned.columns = [col.strip().lower().replace(" ", "_") for col in cleaned.columns]

    if "date" in cleaned.columns:
        cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce")

    before_drop = len(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    removed = before_drop - len(cleaned)
    print(f"\nRemoved duplicate rows: {removed}")

    numeric_columns = cleaned.select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = cleaned.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    for col in numeric_columns:
        cleaned[col] = cleaned[col].fillna(cleaned[col].median())

    for col in categorical_columns:
        cleaned[col] = cleaned[col].fillna("Unknown")

    if "date" in cleaned.columns and cleaned["date"].isna().any():
        fallback_date = cleaned["date"].dropna().min()
        if pd.isna(fallback_date):
            fallback_date = pd.Timestamp("2000-01-01")
        cleaned["date"] = cleaned["date"].fillna(fallback_date)

    return cleaned


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create date-related features while avoiding unnecessary duplicates."""
    featured = df.copy()

    if "date" in featured.columns and pd.api.types.is_datetime64_any_dtype(featured["date"]):
        has_weekday = "weekday" in featured.columns
        has_day_of_week = "day_of_week" in featured.columns

        if not has_weekday and not has_day_of_week:
            featured["day_of_week"] = featured["date"].dt.dayofweek

        if "month" not in featured.columns:
            featured["month"] = featured["date"].dt.month

        if "year" not in featured.columns:
            featured["year"] = featured["date"].dt.year

        if "day" not in featured.columns:
            featured["day"] = featured["date"].dt.day

        if "is_weekend" not in featured.columns:
            weekday_source = "day_of_week" if "day_of_week" in featured.columns else "weekday"
            weekday_num = pd.to_numeric(featured[weekday_source], errors="coerce").fillna(0)
            featured["is_weekend"] = (weekday_num >= 5).astype(int)

    return featured


def build_feature_matrix(df: pd.DataFrame):
    """Create X/y and decide which columns are categorical vs numeric."""
    if "sales" not in df.columns:
        raise ValueError("Target column 'sales' is required after cleaning.")

    candidate_features = [
        "store_id",
        "item_id",
        "price",
        "promo",
        "weekday",
        "day_of_week",
        "month",
        "year",
        "is_weekend",
    ]

    available_features = [col for col in candidate_features if col in df.columns and col != "sales"]
    if not available_features:
        raise ValueError("No usable input features were found in the dataset.")

    X = df[available_features].copy()
    y = pd.to_numeric(df["sales"], errors="coerce").fillna(df["sales"].median()).astype(float).values

    forced_categorical = {"store_id", "item_id", "promo"}
    categorical_cols = []
    for col in X.columns:
        if col in forced_categorical:
            categorical_cols.append(col)
        elif X[col].dtype == "object" or str(X[col].dtype).startswith("category"):
            categorical_cols.append(col)

    numeric_cols = [col for col in X.columns if col not in categorical_cols]
    return X, y, categorical_cols, numeric_cols


def prepare_data(
    csv_path: str = "data/retail_sales.csv",
    test_size: float = 0.2,
    random_state: int = 42,
    batch_size: int = 64,
    artifacts_path: str = "outputs/preprocessing_artifacts.joblib",
    save_artifacts: bool = True,
):
    """Full preprocessing pipeline from raw CSV to tensors and DataLoaders."""
    df_raw = load_and_explore_data(csv_path)
    df_clean = clean_data(df_raw)
    df_features = engineer_features(df_clean)

    X, y, categorical_cols, numeric_cols = build_feature_matrix(df_features)

    X_encoded = pd.get_dummies(X, columns=categorical_cols, drop_first=False)
    # Force all columns to numeric to avoid object dtype when converting to tensors.
    X_encoded = X_encoded.apply(pd.to_numeric, errors="coerce")
    feature_columns = X_encoded.columns.tolist()

    scaler = None
    if numeric_cols:
        scaler = StandardScaler()
        X_encoded[numeric_cols] = scaler.fit_transform(X_encoded[numeric_cols])

    # Use float32 for better PyTorch compatibility and lower memory use.
    X_encoded = X_encoded.fillna(0.0).astype(np.float32)

    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded.values,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    X_train_tensor = torch.tensor(X_train.astype(np.float32), dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test.astype(np.float32), dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train.astype(np.float32), dtype=torch.float32).view(-1, 1)
    y_test_tensor = torch.tensor(y_test.astype(np.float32), dtype=torch.float32).view(-1, 1)

    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    artifacts = {
        "scaler": scaler,
        "feature_columns": feature_columns,
        "categorical_cols": categorical_cols,
        "numeric_cols": numeric_cols,
        "input_size": X_train.shape[1],
        "csv_path": csv_path,
    }

    if save_artifacts:
        Path(artifacts_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(artifacts, artifacts_path)
        print(f"Saved preprocessing artifacts to: {artifacts_path}")

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_tensor": X_train_tensor,
        "X_test_tensor": X_test_tensor,
        "y_train_tensor": y_train_tensor,
        "y_test_tensor": y_test_tensor,
        "train_loader": train_loader,
        "test_loader": test_loader,
        "feature_columns": feature_columns,
        "input_size": X_train.shape[1],
    }


if __name__ == "__main__":
    # Running this file directly helps validate preprocessing before training.
    prepare_data()
