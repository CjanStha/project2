import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
import os

# Load the dataset you uploaded
df = pd.read_csv('complete_cafe_dataset (1).csv')

# Define the exact features used in app.py
features = [
    'ward_population', 'ward_population_density', 'competitors_100m',
    'competitors_200m', 'competitors_300m', 'competitors_500m',
    'nearest_competitor_distance', 'competition_density',
    'schools_100m', 'schools_200m', 'schools_500m',
    'nearest_school_distance', 'hospitals_500m',
    'nearest_hospital_distance', 'large_institutions_500m',
    'bus_stops_100m', 'bus_stops_200m', 'bus_stops_500m',
    'nearest_bus_stop_distance', 'roads_500m',
    'nearest_road_distance', 'accessibility_score',
    'foot_traffic_score', 'competition_pressure',
    'population_proximity_score', 'distance_to_city_center',
    'overall_score'
]

X = df[features]
y = df['label'] # Using 'label' column from your CSV

# Encode High/Medium/Low to 0, 1, 2
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Train Random Forest
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y_encoded)

# Save
if not os.path.exists('models'): os.makedirs('models')
joblib.dump(model, 'models/cafe_model.joblib')
joblib.dump(le, 'models/label_encoder.joblib')

print("✅ Model trained and saved in /models folder!")