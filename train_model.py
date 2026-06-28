import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.metrics import silhouette_score
import joblib

# Load data
df = pd.read_csv("Smart_Farming_Crop_Yield_2024.csv")

# Handle missing values
df['irrigation_type'] = df['irrigation_type'].fillna('None')
df['crop_disease_status'] = df['crop_disease_status'].fillna('None')

# Label encoding
cat_cols = ['region', 'crop_type', 'irrigation_type', 'fertilizer_type', 'crop_disease_status']
for col in cat_cols:
    le = LabelEncoder()
    df[col + '_enc'] = le.fit_transform(df[col])

# =====================
# K-MEANS (8 fitur)
# =====================
kmeans_features = [
    'soil_moisture_%', 'soil_pH', 'temperature_C', 'rainfall_mm',
    'humidity_%', 'NDVI_index', 'sunlight_hours', 'pesticide_usage_ml'
]
X_kmeans = df[kmeans_features].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_kmeans)

kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)
kmeans.fit(X_scaled)

sil = silhouette_score(X_scaled, kmeans.labels_)
print(f"K-Means selesai | Silhouette: {sil:.4f} | Inertia: {kmeans.inertia_:.2f}")
print(f"Cluster sizes: {dict(zip(*np.unique(kmeans.labels_, return_counts=True)))}")

# =====================
# RANDOM FOREST (14 fitur)
# =====================
rf_features = [
    'soil_moisture_%', 'soil_pH', 'temperature_C', 'rainfall_mm',
    'humidity_%', 'sunlight_hours', 'pesticide_usage_ml', 'total_days',
    'NDVI_index', 'region_enc', 'crop_type_enc', 'irrigation_type_enc',
    'fertilizer_type_enc', 'crop_disease_status_enc'
]
X_rf = df[rf_features].values
y_rf = df['yield_kg_per_hectare'].values

X_train, X_test, y_train, y_test = train_test_split(
    X_rf, y_rf, test_size=0.2, random_state=42
)

rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)

print(f"Random Forest selesai | R2: {r2:.4f} | RMSE: {rmse:.2f} | MAE: {mae:.2f}")

# =====================
# SIMPAN MODEL
# =====================
joblib.dump({
    "rf_model": rf,
    "kmeans_model": kmeans,
    "scaler": scaler,
    "kmeans_features": kmeans_features,
    "rf_features": rf_features,
}, "smart_farming_model.joblib")

print("Model berhasil disimpan!")
