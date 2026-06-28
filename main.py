from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI(title="Smart Farming API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

bundle = joblib.load("smart_farming_model.joblib")
rf = bundle["rf_model"]
kmeans = bundle["kmeans_model"]
scaler = bundle["scaler"]
rf_features = bundle["rf_features"]
kmeans_features = bundle["kmeans_features"]

class FarmInput(BaseModel):
    soil_moisture: float
    soil_pH: float
    temperature_C: float
    rainfall_mm: float
    humidity: float
    NDVI_index: float
    sunlight_hours: float
    pesticide_usage_ml: float
    total_days: float = 120.0
    region_enc: int = 0
    crop_type_enc: int = 0
    irrigation_type_enc: int = 0
    fertilizer_type_enc: int = 0
    crop_disease_status_enc: int = 0

@app.get("/")
def root():
    return {"message": "Smart Farming API berjalan", "status": "ok"}

@app.post("/predict")
def predict(data: FarmInput):
    # K-Means cluster
    km_input = np.array([[
        data.soil_moisture, data.soil_pH, data.temperature_C,
        data.rainfall_mm, data.humidity, data.NDVI_index,
        data.sunlight_hours, data.pesticide_usage_ml
    ]])
    km_scaled = scaler.transform(km_input)
    cluster = int(kmeans.predict(km_scaled)[0])

    cluster_labels = {
        0: "Lahan Sedang (pH Netral, NDVI Tinggi)",
        1: "Lahan Lembap (Kelembapan Tinggi)",
        2: "Lahan Kering (pH Asam, NDVI Rendah)"
    }

    # Random Forest prediksi yield
    rf_input = np.array([[
        data.soil_moisture, data.soil_pH, data.temperature_C,
        data.rainfall_mm, data.humidity, data.sunlight_hours,
        data.pesticide_usage_ml, data.total_days, data.NDVI_index,
        data.region_enc, data.crop_type_enc, data.irrigation_type_enc,
        data.fertilizer_type_enc, data.crop_disease_status_enc
    ]])
    yield_pred = float(rf.predict(rf_input)[0])

    return {
        "status": "success",
        "cluster": cluster,
        "cluster_label": cluster_labels.get(cluster, "Unknown"),
        "predicted_yield_kg_per_ha": round(yield_pred, 2),
        "catatan": "Prediksi yield bersifat indikatif karena korelasi fitur-target lemah pada dataset ini"
    }
