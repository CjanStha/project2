import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib
import os

# 1. Load your dataset
# Note: Ensure the filename matches your file: 'complete_cafe_dataset (1).csv'
df = pd.read_csv('C:/Users/v15/Desktop/lab1/data/abc.csv')

# 2. Add derived feature used by the backend
if 'large_institutions_500m' not in df.columns:
    df['large_institutions_500m'] = (df['schools_500m'] // 3).clip(upper=5)

# 3. Define the features (Must match the app.py list exactly)
feature_names = [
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

X = df[feature_names]
y = df['label'] # This is the 'High/Medium/Low' target column

# 4. Encode labels (High=0, Low=1, Medium=2)
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# 5. Train the Random Forest
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42)
model.fit(X_train, y_train)

# 6. Save the model and encoder
if not os.path.exists('models'):
    os.makedirs('models')

joblib.dump(model, 'models/cafe_model.joblib')
joblib.dump(le, 'models/label_encoder.joblib')

print(f"✅ Random Forest Model Trained!")
print(f"📊 Accuracy: {model.score(X_test, y_test):.2%}")