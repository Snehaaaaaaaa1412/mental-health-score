import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer, StandardScaler, OrdinalEncoder, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

def train_and_save_model(data_path="Student Social Media And Mental Health Impact.csv", model_output_path="Mental_Health_Model.pkl"):
    print(f"Loading dataset from {data_path}...")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset file not found at '{data_path}'")

    df = pd.read_csv(data_path)
    print(f"Initial dataset shape: {df.shape}")

    # 1. Cleaning
    df = df.drop_duplicates()
    df['Physical_Activity_Hours'] = df['Physical_Activity_Hours'].clip(lower=0)

    # 2. Feature Engineering: Group Country
    top_10_countries = df['Country'].value_counts().index[:10].tolist()
    print(f"Top 10 countries identified: {top_10_countries}")
    
    def group_country(c):
        return c if c in top_10_countries else 'Other'

    df['Grouped_country'] = df['Country'].apply(group_country)

    # 3. Define Feature Columns
    skwewd_col = ['Study_Hours']
    other_numeric_cols = ["Age", "Avg_Daily_Usage_Hours", "Daily_Unlocks", "Physical_Activity_Hours", "Sleep_Hours_Per_Night"]
    ordinal_col = ['Stress_Level']
    normal_col = ["Gender", "Academic_Level", "Most_Used_Platform", "Purpose_Of_Use", "Grouped_country"]

    feature_cols = skwewd_col + other_numeric_cols + ordinal_col + normal_col
    X = df[feature_cols]
    y = df['Mental_Health_Score']

    # 4. Build Preprocessing Pipelines (with SimpleImputer safety nets)
    skew_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('log_transform', FunctionTransformer(np.log1p, validate=False)),
        ('scale', StandardScaler())
    ])

    plain_numeric_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scale', StandardScaler())
    ])

    ordinal_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encode', OrdinalEncoder(categories=[['Low', 'Medium', 'High', 'Very High']]))
    ])

    nominal_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encode', OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("Skewed_Pipeline", skew_pipeline, skwewd_col),
        ("Plain_Numeric", plain_numeric_pipeline, other_numeric_cols),
        ("Ordinal", ordinal_pipeline, ordinal_col),
        ("Normal", nominal_pipeline, normal_col)
    ])

    # 5. Full Pipeline with Tuned Random Forest Hyperparameters
    rf_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('random forest', RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42
        ))
    ])

    # 6. Train/Test Split & Fit
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42)
    print(f"Training on {len(X_train)} samples, testing on {len(X_test)} samples...")

    rf_pipeline.fit(X_train, y_train)

    # 7. Evaluate Performance
    train_preds = rf_pipeline.predict(X_train)
    test_preds = rf_pipeline.predict(X_test)

    train_r2 = r2_score(y_train, train_preds)
    test_r2 = r2_score(y_test, test_preds)
    mae = mean_absolute_error(y_test, test_preds)
    rmse = np.sqrt(mean_squared_error(y_test, test_preds))

    print("=== MODEL EVALUATION METRICS ===")
    print(f"Training R2 Score: {train_r2:.4f}")
    print(f"Testing  R2 Score: {test_r2:.4f}")
    print(f"Testing  MAE:      {mae:.4f}")
    print(f"Testing  RMSE:     {rmse:.4f}")

    # 8. Save Pipeline Artifact
    joblib.dump(rf_pipeline, model_output_path)
    print(f"Successfully saved trained model pipeline to '{model_output_path}'!")

if __name__ == "__main__":
    train_and_save_model()
