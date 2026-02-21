"""
CAFE LOCATION RECOMMENDATION SYSTEM - BACKEND API
Updated with Random Forest ML Integration
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import json
import math
import pandas as pd
import numpy as np
import joblib  # Needed to load the model
from pathlib import Path

app = Flask(__name__)
CORS(app)

# ... (Keep WARD_POPULATION, WARD_AREAS, and FeatureExtractor as they are) ...

# ============================================================================
# ML PREDICTOR CLASS (UPDATED)
# ============================================================================

class Predictor:
    """ML model for suitability prediction using Random Forest"""
    
    def __init__(self):
        # Paths to your saved model files
        self.model_path = Path('models/cafe_model.joblib')
        self.encoder_path = Path('models/label_encoder.joblib')
        
        # This list MUST match the order used during training
        self.feature_names = [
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
        
        self.model = None
        self.label_encoder = None
        self.load_model()

    def load_model(self):
        """Try to load the trained Random Forest model"""
        try:
            if self.model_path.exists() and self.encoder_path.exists():
                self.model = joblib.load(self.model_path)
                self.label_encoder = joblib.load(self.encoder_path)
                print("✓ Random Forest ML model loaded successfully!")
            else:
                print("⚠️ Model files not found. Using rule-based fallback logic.")
        except Exception as e:
            print(f"❌ Error loading model: {e}")

    def predict(self, features):
        """Predict using ML model if available, otherwise use rules"""
        if self.model and self.label_encoder:
            try:
                # 1. Convert feature dict to DataFrame with correct column order
                input_data = pd.DataFrame([features])[self.feature_names]
                
                # 2. Get prediction and probabilities
                prediction_idx = self.model.predict(input_data)[0]
                probabilities = self.model.predict_proba(input_data)[0]
                
                # 3. Decode the label (0, 1, 2 -> High, Medium, Low)
                suitability = self.label_encoder.inverse_transform([prediction_idx])[0]
                confidence = float(np.max(probabilities))

                return {
                    'suitability': suitability,
                    'confidence': confidence,
                    'score': float(features['overall_score']),
                    'probabilities': {
                        label: float(prob) for label, prob in zip(self.label_encoder.classes_, probabilities)
                    }
                }
            except Exception as e:
                print(f"ML Prediction failed, falling back: {e}")
                return self._fallback_predict(features)
        else:
            return self._fallback_predict(features)

    def _fallback_predict(self, features):
        """Your original rule-based logic (used if ML model isn't ready)"""
        score = features['overall_score']
        if score >= 18: suit = 'High'
        elif score >= 12: suit = 'Medium'
        else: suit = 'Low'
        
        return {
            'suitability': suit,
            'confidence': 0.70, # Fixed confidence for fallback
            'score': float(score),
            'probabilities': {'High': 0.33, 'Medium': 0.33, 'Low': 0.33}
        }

# ... (Keep RecommendationEngine and Flask Routes as they are) ...