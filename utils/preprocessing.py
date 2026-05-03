import pandas as pd
import numpy as np
import joblib
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder


def load_data(path: str) -> pd.DataFrame:
    """
    Load CKD dataset from CSV.
    """
    df = pd.read_csv(path)
    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw CKD dataset.
    """
    df = df.copy()

    # Drop id column if present
    if "id" in df.columns:
        df.drop(columns=["id"], inplace=True)

    # Replace weird missing / dirty values
    df.replace("?", np.nan, inplace=True)
    df.replace("\t?", np.nan, inplace=True)
    df.replace(" yes", "yes", inplace=True)
    df.replace(" no", "no", inplace=True)

    # Strip whitespace from object columns
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].astype(str).str.strip()

    # Fix known target label variants
    if "classification" in df.columns:
        df["classification"] = df["classification"].replace({
            "ckd": "ckd",
            "ckd\t": "ckd",
            "notckd": "notckd"
        })

    # Convert likely numeric columns
    numeric_candidates = [
        "age", "bp", "sg", "al", "su", "bgr", "bu", "sc",
        "sod", "pot", "hemo", "pcv", "wc", "rc"
    ]

    for col in numeric_candidates:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def preprocess_training_data(df: pd.DataFrame):
    """
    Preprocess dataset for training.
    Returns:
        X_scaled, y, scaler, label_encoders, feature_columns
    """
    df = clean_dataset(df)

    if "classification" not in df.columns:
        raise ValueError("Target column 'classification' not found in dataset.")

    # Separate target
    y = df["classification"].map({"ckd": 1, "notckd": 0})
    if y.isnull().any():
        raise ValueError("Unexpected values found in 'classification' column.")

    X = df.drop(columns=["classification"])

    # Split columns
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()

    # Impute numeric columns
    if numeric_cols:
        num_imputer = SimpleImputer(strategy="median")
        X[numeric_cols] = num_imputer.fit_transform(X[numeric_cols])

    # Impute categorical columns
    if categorical_cols:
        cat_imputer = SimpleImputer(strategy="most_frequent")
        X[categorical_cols] = cat_imputer.fit_transform(X[categorical_cols])

    # Encode categorical columns
    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le

    feature_columns = X.columns.tolist()

    # Scale all features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler, label_encoders, feature_columns


def save_preprocessing_objects(scaler, label_encoders, feature_columns, save_dir="models"):
    """
    Save scaler, encoders, and feature list.
    """
    joblib.dump(scaler, f"{save_dir}/scaler.pkl")
    joblib.dump(label_encoders, f"{save_dir}/label_encoders.pkl")
    joblib.dump(feature_columns, f"{save_dir}/feature_columns.pkl")


def transform_single_input(input_dict: dict, save_dir="models"):
    """
    Transform one input sample for Flask prediction.
    """
    scaler = joblib.load(f"{save_dir}/scaler.pkl")
    label_encoders = joblib.load(f"{save_dir}/label_encoders.pkl")
    feature_columns = joblib.load(f"{save_dir}/feature_columns.pkl")

    df = pd.DataFrame([input_dict])

    # Ensure exact column order
    df = df[feature_columns]

    # Convert numeric columns safely
    for col in df.columns:
        if col not in label_encoders:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Fill numeric missing with 0 for app input fallback
    numeric_cols = [col for col in df.columns if col not in label_encoders]
    if numeric_cols:
        df[numeric_cols] = df[numeric_cols].fillna(0)

    # Encode categorical columns
    for col, le in label_encoders.items():
        value = str(df.at[0, col]).strip()

        if value not in le.classes_:
            # fallback to first known class if unseen
            value = le.classes_[0]

        df[col] = le.transform([value])

    X_scaled = scaler.transform(df)
    return X_scaled