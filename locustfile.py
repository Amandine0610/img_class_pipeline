import os
import time
import random
import base64
from locust import HttpUser, task, between
from PIL import Image
import io
import numpy as np

class MLPipelineUser(HttpUser):
    """Locust user class for testing the ML Pipeline API."""
    
    wait_time = between(1, 3)  # Wait 1-3 seconds between requests
    
    def on_start(self):
        """Called when a user starts."""
        print(f"Starting user {self.user_id}")
        
        # Check if API is healthy
        response = self.client.get("/health")
        if response.status_code != 200:
            print(f"API health check failed: {response.status_code}")
    
    @task(3)
    def health_check(self):
        """Health check endpoint - high frequency."""
        with self.client.get("/health", catch_response=True) as response:
            if response.status_code == 200:
                response.success()
            else:
                response.failure(f"Health check failed: {response.status_code}")
    
    @task(2)
    def get_model_info(self):
        """Get model information."""
        with self.client.get("/model_info", catch_response=True) as response:
            if response.status_code == 200:
                response.success()
            else:
                response.failure(f"Model info failed: {response.status_code}")
    
    @task(2)
    def get_metrics(self):
        """Get model metrics."""
        with self.client.get("/metrics", catch_response=True) as response:
            if response.status_code == 200:
                response.success()
            else:
                response.failure(f"Metrics failed: {response.status_code}")
    
    @task(1)
    def predict_single_image(self):
        """Predict a single image."""
        # Create a random test image
        img_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        img = Image.fromarray(img_array)
        
        # Convert to bytes
        img_byte_arr = io.BytesIO()
        img.save(img_byte_arr, format='JPEG')
        img_byte_arr = img_byte_arr.getvalue()
        
        # Make prediction request
        with self.client.post(
            "/predict",
            files={"image": ("test_image.jpg", img_byte_arr, "image/jpeg")},
            catch_response=True
        ) as response:
            if response.status_code == 200:
                response.success()
            else:
                response.failure(f"Prediction failed: {response.status_code}")
    
    @task(1)
    def predict_batch_images(self):
        """Predict multiple images."""
        # Create multiple random test images
        images = []
        for i in range(random.randint(2, 5)):  # 2-5 images
            img_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            img = Image.fromarray(img_array)
            
            img_byte_arr = io.BytesIO()
            img.save(img_byte_arr, format='JPEG')
            img_byte_arr = img_byte_arr.getvalue()
            
            images.append(("images", (f"test_image_{i}.jpg", img_byte_arr, "image/jpeg")))
        
        # Make batch prediction request
        with self.client.post(
            "/predict_batch",
            files=images,
            catch_response=True
        ) as response:
            if response.status_code == 200:
                response.success()
            else:
                response.failure(f"Batch prediction failed: {response.status_code}")
    
    @task(1)
    def predict_base64_image(self):
        """Predict using base64 encoded image."""
        # Create a random test image
        img_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        img = Image.fromarray(img_array)
        
        # Convert to base64
        img_byte_arr = io.BytesIO()
        img.save(img_byte_arr, format='JPEG')
        img_byte_arr = img_byte_arr.getvalue()
        img_base64 = base64.b64encode(img_byte_arr).decode('utf-8')
        
        # Make prediction request
        with self.client.post(
            "/predict",
            json={"image_data": img_base64},
            headers={"Content-Type": "application/json"},
            catch_response=True
        ) as response:
            if response.status_code == 200:
                response.success()
            else:
                response.failure(f"Base64 prediction failed: {response.status_code}")
    
    @task(1)
    def get_training_status(self):
        """Get training status."""
        with self.client.get("/training_status", catch_response=True) as response:
            if response.status_code == 200:
                response.success()
            else:
                response.failure(f"Training status failed: {response.status_code}")
    
    @task(1)
    def get_api_docs(self):
        """Get API documentation."""
        with self.client.get("/docs", catch_response=True) as response:
            if response.status_code == 200:
                response.success()
            else:
                response.failure(f"API docs failed: {response.status_code}")

class HighLoadUser(HttpUser):
    """High load user for stress testing."""
    
    wait_time = between(0.1, 0.5)  # Very fast requests
    
    @task(5)
    def rapid_health_checks(self):
        """Rapid health checks."""
        self.client.get("/health")
    
    @task(3)
    def rapid_predictions(self):
        """Rapid predictions."""
        # Create a small random image
        img_array = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        img = Image.fromarray(img_array)
        
        img_byte_arr = io.BytesIO()
        img.save(img_byte_arr, format='JPEG')
        img_byte_arr = img_byte_arr.getvalue()
        
        self.client.post(
            "/predict",
            files={"image": ("test_image.jpg", img_byte_arr, "image/jpeg")}
        )

class ModelRetrainingUser(HttpUser):
    """User for testing model retraining functionality."""
    
    wait_time = between(5, 10)  # Longer waits for retraining
    
    @task(1)
    def trigger_retraining(self):
        """Trigger model retraining (simulated)."""
        # Create a dummy ZIP file for retraining
        import zipfile
        import tempfile
        
        with tempfile.NamedTemporaryFile(suffix='.zip', delete=False) as tmp_file:
            with zipfile.ZipFile(tmp_file.name, 'w') as zipf:
                # Add dummy data
                zipf.writestr('dummy.txt', 'dummy data')
            
            # Upload for retraining
            with open(tmp_file.name, 'rb') as f:
                with self.client.post(
                    "/retrain",
                    files={"data": ("training_data.zip", f, "application/zip")},
                    catch_response=True
                ) as response:
                    if response.status_code in [200, 409]:  # 409 means training already in progress
                        response.success()
                    else:
                        response.failure(f"Retraining failed: {response.status_code}")
            
            # Clean up
            os.unlink(tmp_file.name)

# Custom events for monitoring
from locust import events

@events.request.add_listener
def my_request_handler(request_type, name, response_time, response_length, response,
                      context, exception, start_time, url, **kwargs):
    """Custom request handler for detailed monitoring."""
    if exception:
        print(f"Request failed: {name} - {exception}")
    else:
        print(f"Request completed: {name} - {response_time}ms - {response.status_code}")

@events.test_start.add_listener
def on_test_start(environment, **kwargs):
    """Called when a test is starting."""
    print("Load test starting...")

@events.test_stop.add_listener
def on_test_stop(environment, **kwargs):
    """Called when a test is ending."""
    print("Load test completed.")

# Configuration for different test scenarios
class Config:
    """Configuration for different load test scenarios."""
    
    @staticmethod
    def get_baseline_config():
        """Baseline configuration - normal load."""
        return {
            'users': 10,
            'spawn_rate': 2,
            'run_time': '2m'
        }
    
    @staticmethod
    def get_stress_config():
        """Stress test configuration."""
        return {
            'users': 50,
            'spawn_rate': 5,
            'run_time': '5m'
        }
    
    @staticmethod
    def get_peak_config():
        """Peak load configuration."""
        return {
            'users': 100,
            'spawn_rate': 10,
            'run_time': '3m'
        }

if __name__ == "__main__":
    print("Locust load testing file for ML Pipeline API")
    print("Run with: locust -f locustfile.py --host=http://localhost:8000")
    print("\nTest scenarios:")
    print("1. Baseline: locust -f locustfile.py --host=http://localhost:8000 --users 10 --spawn-rate 2 --run-time 2m")
    print("2. Stress: locust -f locustfile.py --host=http://localhost:8000 --users 50 --spawn-rate 5 --run-time 5m")
    print("3. Peak: locust -f locustfile.py --host=http://localhost:8000 --users 100 --spawn-rate 10 --run-time 3m")