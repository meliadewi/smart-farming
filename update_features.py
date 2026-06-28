import re

with open('train_model.py', 'r') as f:
    content = f.read()

old_block = '''cluster_features = [
    "soil_moisture_%", "soil_pH", "NDVI_index",
    "pesticide_usage_ml", "rainfall_mm"
    # tambahkan fitur lain sampai total 8 sesuai laporan kamu
]'''

new_block = '''cluster_features = [
    "soil_moisture_%", "soil_pH", "temperature_C", "rainfall_mm",
    "humidity_%", "NDVI_index", "sunlight_hours", "pesticide_usage_ml"
]'''

content = content.replace(old_block, new_block)

with open('train_model.py', 'w') as f:
    f.write(content)

print("train_model.py berhasil diupdate.")
