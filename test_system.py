import os
import sys
import unittest
import pandas as pd
from fastapi.testclient import TestClient

# Ensure root dir is in path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from train import train_and_save_model
from main import app, MODEL_PATH

class TestMentalHealthScoreProject(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # 1. Train and save model artifact
        print("\n--- [TEST] Training model artifact ---")
        train_and_save_model()
        cls.client = TestClient(app)

    def test_01_model_artifact_exists(self):
        self.assertTrue(os.path.exists("Mental_Health_Model.pkl"), "Model file Mental_Health_Model.pkl should exist after training")

    def test_02_root_endpoint(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data.get("status"), "online")
        self.assertTrue(data.get("model_loaded"))

    def test_03_health_endpoint(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data.get("status"), "healthy")

    def test_04_valid_prediction(self):
        payload = {
            "age": 21,
            "gender": "Male",
            "country": "India",
            "academic_level": "Undergraduate",
            "most_used_platform": "Instagram",
            "purpose_of_use": "Entertainment",
            "avg_daily_usage_hours": 4.5,
            "daily_unlocks": 50,
            "study_hours": 5.0,
            "physical_activity_hours": 1.5,
            "sleep_hours_per_night": 7.0,
            "stress_level": "Medium"
        }
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("predicted_mental_health_score", data)
        score = data["predicted_mental_health_score"]
        self.assertIsInstance(score, float)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 10.0)
        print(f"Sample prediction result for {payload['country']} / {payload['most_used_platform']}: {score}")

    def test_05_unseen_country_prediction(self):
        # Test high-cardinality fallback to 'Other'
        payload = {
            "age": 25,
            "gender": "Female",
            "country": "Japan", # Not in top 10
            "academic_level": "Graduate",
            "most_used_platform": "YouTube",
            "purpose_of_use": "Education",
            "avg_daily_usage_hours": 2.0,
            "daily_unlocks": 30,
            "study_hours": 8.0,
            "physical_activity_hours": 2.0,
            "sleep_hours_per_night": 8.0,
            "stress_level": "Low"
        }
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        score = data["predicted_mental_health_score"]
        self.assertIsInstance(score, float)
        print(f"Sample prediction result for unseen country ({payload['country']}): {score}")

    def test_06_invalid_payload_validation(self):
        # Test boundary violation: sleep_hours_per_night = 25 (max is 24)
        payload = {
            "age": 21,
            "gender": "Male",
            "country": "India",
            "academic_level": "Undergraduate",
            "most_used_platform": "Instagram",
            "purpose_of_use": "Entertainment",
            "avg_daily_usage_hours": 4.5,
            "daily_unlocks": 50,
            "study_hours": 5.0,
            "physical_activity_hours": 1.5,
            "sleep_hours_per_night": 25.0, # INVALID
            "stress_level": "Medium"
        }
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 422)

if __name__ == "__main__":
    unittest.main()
