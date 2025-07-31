from locust import HttpUser, task, between
import base64
import io
import numpy as np
from PIL import Image
import json
import random

class MLPipelineUser(HttpUser):
    """
    Locust user class for load testing the ML Image Classification Pipeline.
    
    This simulates realistic user behavior including:
    - Health checks
    - Single image predictions
    - Batch predictions
    - Model statistics requests
    - Training data uploads
    """
    
    wait_time = between(1, 3)  # Wait 1-3 seconds between tasks
    
    def on_start(self):
        """Initialize test data when user starts."""
        self.test_images = self.generate_test_images()
        
    def generate_test_images(self, count=5):
        """Generate synthetic test images for load testing."""
        images = []
        
        for i in range(count):
            # Create a random RGB image
            img_array = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
            img = Image.fromarray(img_array)
            
            # Convert to bytes
            img_bytes = io.BytesIO()
            img.save(img_bytes, format='PNG')
            img_bytes.seek(0)
            
            # Convert to base64 for API testing
            img_base64 = base64.b64encode(img_bytes.getvalue()).decode('utf-8')
            
            images.append({
                'bytes': img_bytes.getvalue(),
                'base64': img_base64,
                'filename': f'test_image_{i}.png'
            })
            
        return images
    
    @task(10)
    def health_check(self):
        """Test health check endpoint - most frequent task."""
        with self.client.get("/health", catch_response=True) as response:
            if response.status_code == 200:
                response.success()
            else:
                response.failure(f"Health check failed: {response.status_code}")
    
    @task(5)
    def get_model_stats(self):
        """Test model statistics endpoint."""
        with self.client.get("/stats", catch_response=True) as response:
            if response.status_code == 200:
                try:
                    data = response.json()
                    if 'total_predictions' in data:
                        response.success()
                    else:
                        response.failure("Invalid stats response format")
                except json.JSONDecodeError:
                    response.failure("Invalid JSON response")
            else:
                response.failure(f"Stats request failed: {response.status_code}")
    
    @task(8)
    def single_image_prediction(self):
        """Test single image prediction endpoint."""
        test_image = random.choice(self.test_images)
        
        files = {
            'file': (test_image['filename'], test_image['bytes'], 'image/png')
        }
        
        with self.client.post("/predict", files=files, catch_response=True) as response:
            if response.status_code == 200:
                try:
                    data = response.json()
                    if 'predicted_class' in data and 'confidence' in data:
                        response.success()
                    else:
                        response.failure("Invalid prediction response format")
                except json.JSONDecodeError:
                    response.failure("Invalid JSON response")
            elif response.status_code == 503:
                response.failure("Service unavailable - model not loaded")
            else:
                response.failure(f"Prediction failed: {response.status_code}")
    
    @task(3)
    def base64_prediction(self):
        """Test base64 image prediction endpoint."""
        test_image = random.choice(self.test_images)
        
        payload = {
            'image': test_image['base64']
        }
        
        with self.client.post("/predict-base64", 
                             json=payload, 
                             catch_response=True) as response:
            if response.status_code == 200:
                try:
                    data = response.json()
                    if 'predicted_class' in data and 'confidence' in data:
                        response.success()
                    else:
                        response.failure("Invalid prediction response format")
                except json.JSONDecodeError:
                    response.failure("Invalid JSON response")
            elif response.status_code == 503:
                response.failure("Service unavailable - model not loaded")
            else:
                response.failure(f"Base64 prediction failed: {response.status_code}")
    
    @task(2)
    def batch_prediction(self):
        """Test batch prediction endpoint."""
        # Select 2-5 random images for batch processing
        batch_size = random.randint(2, min(5, len(self.test_images)))
        selected_images = random.sample(self.test_images, batch_size)
        
        files = []
        for i, img in enumerate(selected_images):
            files.append(('files', (img['filename'], img['bytes'], 'image/png')))
        
        with self.client.post("/batch-predict", 
                             files=files, 
                             catch_response=True) as response:
            if response.status_code == 200:
                try:
                    data = response.json()
                    if 'results' in data and len(data['results']) == batch_size:
                        response.success()
                    else:
                        response.failure("Invalid batch prediction response")
                except json.JSONDecodeError:
                    response.failure("Invalid JSON response")
            elif response.status_code == 503:
                response.failure("Service unavailable - model not loaded")
            else:
                response.failure(f"Batch prediction failed: {response.status_code}")
    
    @task(2)
    def get_model_info(self):
        """Test model information endpoint."""
        with self.client.get("/model-info", catch_response=True) as response:
            if response.status_code == 200:
                try:
                    data = response.json()
                    if 'model_info' in data:
                        response.success()
                    else:
                        response.failure("Invalid model info response")
                except json.JSONDecodeError:
                    response.failure("Invalid JSON response")
            else:
                response.failure(f"Model info request failed: {response.status_code}")
    
    @task(1)
    def get_monitoring_data(self):
        """Test monitoring endpoint."""
        with self.client.get("/monitoring", catch_response=True) as response:
            if response.status_code == 200:
                try:
                    data = response.json()
                    response.success()
                except json.JSONDecodeError:
                    response.failure("Invalid JSON response")
            elif response.status_code == 503:
                response.failure("Monitoring service unavailable")
            else:
                response.failure(f"Monitoring request failed: {response.status_code}")
    
    @task(1)
    def get_retrain_status(self):
        """Test retraining status endpoint."""
        with self.client.get("/retrain-status", catch_response=True) as response:
            if response.status_code == 200:
                try:
                    data = response.json()
                    if 'status' in data:
                        response.success()
                    else:
                        response.failure("Invalid retrain status response")
                except json.JSONDecodeError:
                    response.failure("Invalid JSON response")
            else:
                response.failure(f"Retrain status request failed: {response.status_code}")

class HighLoadUser(MLPipelineUser):
    """
    High-load user for stress testing.
    Makes requests more frequently with shorter wait times.
    """
    wait_time = between(0.1, 0.5)  # Very short wait times
    
    @task(15)
    def rapid_predictions(self):
        """Rapid-fire predictions for stress testing."""
        self.single_image_prediction()

class RetrainingUser(HttpUser):
    """
    Specialized user for testing retraining functionality.
    This user focuses on upload and retraining operations.
    """
    wait_time = between(5, 10)  # Longer wait times for heavy operations
    
    def on_start(self):
        """Initialize test data for retraining."""
        self.test_images = self.generate_training_images()
    
    def generate_training_images(self, count=3):
        """Generate synthetic training images."""
        images = []
        
        for i in range(count):
            # Create a random RGB image
            img_array = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
            img = Image.fromarray(img_array)
            
            # Convert to bytes
            img_bytes = io.BytesIO()
            img.save(img_bytes, format='PNG')
            img_bytes.seek(0)
            
            images.append({
                'bytes': img_bytes.getvalue(),
                'filename': f'training_image_{i}.png'
            })
            
        return images
    
    @task(3)
    def upload_training_data(self):
        """Test training data upload."""
        test_image = random.choice(self.test_images)
        class_name = random.choice(['cat', 'dog', 'bird', 'car', 'plane'])
        
        files = {
            'file': (test_image['filename'], test_image['bytes'], 'image/png')
        }
        data = {
            'class_name': class_name
        }
        
        with self.client.post("/upload-training-data", 
                             files=files, 
                             data=data,
                             catch_response=True) as response:
            if response.status_code == 200:
                try:
                    result = response.json()
                    if 'message' in result:
                        response.success()
                    else:
                        response.failure("Invalid upload response")
                except json.JSONDecodeError:
                    response.failure("Invalid JSON response")
            else:
                response.failure(f"Upload failed: {response.status_code}")
    
    @task(1)
    def trigger_retraining(self):
        """Test retraining trigger (less frequent)."""
        with self.client.post("/retrain", catch_response=True) as response:
            if response.status_code == 200:
                try:
                    result = response.json()
                    if 'message' in result:
                        response.success()
                    else:
                        response.failure("Invalid retrain response")
                except json.JSONDecodeError:
                    response.failure("Invalid JSON response")
            else:
                response.failure(f"Retraining trigger failed: {response.status_code}")

# Custom load test scenarios
class LoadTestScenarios:
    """
    Predefined load test scenarios for different testing purposes.
    """
    
    @staticmethod
    def normal_load():
        """Normal operational load simulation."""
        return {
            'users': 10,
            'spawn_rate': 2,
            'run_time': '5m'
        }
    
    @staticmethod
    def peak_load():
        """Peak traffic simulation."""
        return {
            'users': 50,
            'spawn_rate': 5,
            'run_time': '10m'
        }
    
    @staticmethod
    def stress_test():
        """Stress test to find breaking point."""
        return {
            'users': 100,
            'spawn_rate': 10,
            'run_time': '15m'
        }
    
    @staticmethod
    def endurance_test():
        """Long-running test for stability."""
        return {
            'users': 20,
            'spawn_rate': 2,
            'run_time': '30m'
        }

if __name__ == "__main__":
    """
    Run load tests with different scenarios.
    
    Usage examples:
    
    # Normal load test
    locust -f locustfile.py --host=http://localhost:8000 -u 10 -r 2 -t 5m
    
    # Peak load test
    locust -f locustfile.py --host=http://localhost:8000 -u 50 -r 5 -t 10m
    
    # Stress test
    locust -f locustfile.py --host=http://localhost:8000 -u 100 -r 10 -t 15m
    
    # Web UI mode
    locust -f locustfile.py --host=http://localhost:8000
    """
    print("Load testing configuration loaded.")
    print("Available user classes:")
    print("- MLPipelineUser: Standard user behavior")
    print("- HighLoadUser: High-frequency requests")
    print("- RetrainingUser: Upload and retraining focused")
    print("\nExample commands:")
    print("locust -f locustfile.py --host=http://localhost:8000 -u 10 -r 2 -t 5m")
    print("locust -f locustfile.py --host=http://localhost:8000 --web-host=0.0.0.0")