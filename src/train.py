# src/train.py ← REPLACE 100% WITH THIS
import mlflow
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import xgboost as xgb
import os

# FORCE LOCAL TRACKING
mlflow.set_tracking_uri("file:./mlflow")
os.makedirs("mlflow/artifacts", exist_ok=True)

print("Loading data...")
df = pd.read_csv("data/immo_data.csv", nrows=40000)

df = df.dropna(subset=['totalRent'])
df = df[(df['totalRent'] > 200) & (df['totalRent'] < 4000)]
df = df[(df['livingSpace'] > 20) & (df['livingSpace'] < 300)]

features = ['regio1', 'regio2', 'regio3', 'livingSpace', 'noRooms', 'yearConstructed', 'typeOfFlat']
X = df[features].fillna({'regio3': 'Unknown', 'yearConstructed': 1990})
y = df['totalRent']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

prep = ColumnTransformer([
    ('num', SimpleImputer(strategy='median'), ['livingSpace', 'noRooms', 'yearConstructed']),
    ('cat', OneHotEncoder(handle_unknown='ignore', max_categories=30), ['regio1', 'regio2', 'regio3', 'typeOfFlat'])
])

model = Pipeline([
    ('prep', prep),
    ('xgb', xgb.XGBRegressor(n_estimators=200, max_depth=8, random_state=42))
])

print("Training...")
model.fit(X_train, y_train)

print("Logging to MLflow...")
with mlflow.start_run(run_name="FINAL-WORKING-RUN"):
    mlflow.sklearn.log_model(model, "housing_model")  # ← THIS IS CRITICAL
    run_id = mlflow.active_run().info.run_id
    model_uri = f"runs:/{run_id}/housing_model"
    
    # REGISTER WITH EXACT NAME
    mlflow.register_model(model_uri, "GermanHousingModel")
    print(f"MODEL REGISTERED AS GermanHousingModel (run_id: {run_id})")