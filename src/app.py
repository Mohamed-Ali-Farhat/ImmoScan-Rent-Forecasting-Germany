# src/app.py  ← REPLACE YOUR FILE WITH THIS
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import mlflow.pyfunc
import pandas as pd
import os

# CRITICAL: Force correct local path
mlflow.set_tracking_uri("file:./mlflow")

app = FastAPI(title="German Housing API - FIXED")

# Load model with error handling
print("Loading model from MLflow...")
try:
    # This line works 100% on Windows now
    model = mlflow.pyfunc.load_model("models:/GermanHousingModel/latest")
    print("MODEL LOADED SUCCESSFULLY!")
except Exception as e:
    print(f"LOAD FAILED: {e}")
    model = None

class HousingInput(BaseModel):
    regio1: str = "Bayern"
    regio2: str = "Muenchen"
    regio3: str = "Schwabing"
    livingSpace: float = 80.0
    noRooms: float = 3.0
    yearConstructed: int = 2000
    typeOfFlat: str = "apartment"
    floor: int = 2
    hasKitchen: bool = True
    balcony: bool = True
    garden: bool = False

@app.get("/")
def home():
    return {"status": "API RUNNING", "model_loaded": model is not None}

@app.post("/predict")
def predict(data: HousingInput):
    if model is None:
        raise HTTPException(status_code=500, detail="Model failed to load. Run train.py first!")
    
    try:
        df = pd.DataFrame([data.dict()])
        pred = float(model.predict(df)[0])
        return {
            "predicted_total_rent_eur": round(pred, 2),
            "location": f"{data.regio3}, {data.regio2}",
            "model": "GermanHousingModel"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")