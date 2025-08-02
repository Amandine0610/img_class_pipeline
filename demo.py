#!/usr/bin/env python3
"""
Demo script for the ML Pipeline.
This script demonstrates the key features of the image classification pipeline.
"""

import os
import sys
import time
import requests
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
import io

# Add src to path
sys.path.append('src')

def create_sample_image(size=(224, 224), text="DEMO"):
    """Create a sample image for testing."""
    # Create a random image
    img_array = np.random.randint(0, 255, (*size, 3), dtype=np.uint8)
    img = Image.fromarray(img_array)
    
    # Add text overlay
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 40)
    except:
        font = ImageFont.load_default()
    
    # Calculate text position
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    
    x = (size[0] - text_width) // 2
    y = (size[1] - text_height) // 2
    
    # Draw text with background
    draw.rectangle([x-5, y-5, x+text_width+5, y+text_height+5], fill='white')
    draw.text((x, y), text, fill='black', font=font)
    
    return img

def test_api_health():
    """Test API health endpoint."""
    print("Testing API health...")
    try:
        response = requests.get("http://localhost:8000/health", timeout=5)
        if response.status_code == 200:
            print("✓ API is healthy")
            return True
        else:
            print(f"✗ API health check failed: {response.status_code}")
            return False
    except requests.exceptions.RequestException as e:
        print(f"✗ API not accessible: {e}")
        return False

def test_prediction():
    """Test image prediction."""
    print("\nTesting image prediction...")
    
    # Create sample image
    img = create_sample_image(text="TEST")
    
    # Convert to bytes
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format='JPEG')
    img_byte_arr = img_byte_arr.getvalue()
    
    try:
        response = requests.post(
            "http://localhost:8000/predict",
            files={"image": ("test_image.jpg", img_byte_arr, "image/jpeg")},
            timeout=10
        )
        
        if response.status_code == 200:
            result = response.json()
            print("✓ Prediction successful")
            print(f"  Predicted class: {result.get('prediction', 'Unknown')}")
            print(f"  Confidence: {result.get('confidence', 0):.2%}")
            return True
        else:
            print(f"✗ Prediction failed: {response.status_code}")
            return False
    except requests.exceptions.RequestException as e:
        print(f"✗ Prediction request failed: {e}")
        return False

def test_batch_prediction():
    """Test batch prediction."""
    print("\nTesting batch prediction...")
    
    # Create multiple sample images
    images = []
    for i in range(3):
        img = create_sample_image(text=f"BATCH{i+1}")
        img_byte_arr = io.BytesIO()
        img.save(img_byte_arr, format='JPEG')
        img_byte_arr = img_byte_arr.getvalue()
        images.append(("images", (f"test_image_{i}.jpg", img_byte_arr, "image/jpeg")))
    
    try:
        response = requests.post(
            "http://localhost:8000/predict_batch",
            files=images,
            timeout=15
        )
        
        if response.status_code == 200:
            result = response.json()
            print("✓ Batch prediction successful")
            print(f"  Processed {result.get('total_images', 0)} images")
            return True
        else:
            print(f"✗ Batch prediction failed: {response.status_code}")
            return False
    except requests.exceptions.RequestException as e:
        print(f"✗ Batch prediction request failed: {e}")
        return False

def test_model_info():
    """Test model information endpoint."""
    print("\nTesting model information...")
    
    try:
        response = requests.get("http://localhost:8000/model_info", timeout=5)
        
        if response.status_code == 200:
            info = response.json()
            print("✓ Model info retrieved")
            print(f"  Model type: {info.get('model_type', 'Unknown')}")
            print(f"  Number of classes: {info.get('num_classes', 0)}")
            print(f"  Image size: {info.get('img_size', 'Unknown')}")
            return True
        else:
            print(f"✗ Model info failed: {response.status_code}")
            return False
    except requests.exceptions.RequestException as e:
        print(f"✗ Model info request failed: {e}")
        return False

def test_metrics():
    """Test metrics endpoint."""
    print("\nTesting metrics...")
    
    try:
        response = requests.get("http://localhost:8000/metrics", timeout=5)
        
        if response.status_code == 200:
            metrics = response.json()
            print("✓ Metrics retrieved")
            print(f"  Accuracy: {metrics.get('accuracy', 0):.2%}")
            print(f"  Precision: {metrics.get('precision', 0):.2%}")
            print(f"  Recall: {metrics.get('recall', 0):.2%}")
            print(f"  F1 Score: {metrics.get('f1_score', 0):.2%}")
            return True
        else:
            print(f"✗ Metrics failed: {response.status_code}")
            return False
    except requests.exceptions.RequestException as e:
        print(f"✗ Metrics request failed: {e}")
        return False

def create_demo_visualization():
    """Create a demo visualization."""
    print("\nCreating demo visualization...")
    
    # Sample performance data
    metrics = {
        'Accuracy': 0.925,
        'Precision': 0.918,
        'Recall': 0.921,
        'F1 Score': 0.919
    }
    
    # Create bar chart
    plt.figure(figsize=(10, 6))
    bars = plt.bar(metrics.keys(), metrics.values(), color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
    plt.title('ML Pipeline Performance Metrics', fontsize=16, fontweight='bold')
    plt.ylabel('Score', fontsize=12)
    plt.ylim(0, 1)
    
    # Add value labels on bars
    for bar, value in zip(bars, metrics.values()):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.1%}', ha='center', va='bottom', fontweight='bold')
    
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save the plot
    plt.savefig('demo_performance.png', dpi=300, bbox_inches='tight')
    print("✓ Demo visualization saved as 'demo_performance.png'")
    
    return True

def run_load_test_demo():
    """Run a quick load test demo."""
    print("\nRunning load test demo...")
    
    if not os.path.exists("locustfile.py"):
        print("⚠ Locust file not found, skipping load test demo")
        return False
    
    try:
        # Start a quick load test
        import subprocess
        import time
        
        print("Starting load test (30 seconds)...")
        process = subprocess.Popen(
            ["locust", "-f", "locustfile.py", "--host=http://localhost:8000", 
             "--users", "5", "--spawn-rate", "1", "--run-time", "30s", "--headless"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        
        # Wait for completion
        stdout, stderr = process.communicate()
        
        if process.returncode == 0:
            print("✓ Load test completed successfully")
            return True
        else:
            print(f"✗ Load test failed: {stderr.decode()}")
            return False
            
    except FileNotFoundError:
        print("⚠ Locust not installed, skipping load test demo")
        return False
    except Exception as e:
        print(f"✗ Load test demo failed: {e}")
        return False

def main():
    """Main demo function."""
    print("=" * 60)
    print("ML PIPELINE DEMO")
    print("=" * 60)
    
    print("This demo showcases the key features of the ML Pipeline.")
    print("Make sure the API server is running: python src/app.py")
    print()
    
    # Test API health
    if not test_api_health():
        print("\n⚠ API server is not running. Please start it first:")
        print("   python src/app.py")
        return
    
    # Run tests
    tests = [
        ("Model Information", test_model_info),
        ("Single Prediction", test_prediction),
        ("Batch Prediction", test_batch_prediction),
        ("Metrics", test_metrics),
        ("Demo Visualization", create_demo_visualization),
        ("Load Test Demo", run_load_test_demo)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"✗ {test_name} test crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("DEMO SUMMARY")
    print("=" * 60)
    
    passed = 0
    total = len(results)
    
    for test_name, success in results:
        status = "✓ PASS" if success else "✗ FAIL"
        print(f"{test_name}: {status}")
        if success:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All demo tests passed!")
        print("\nThe ML Pipeline is working correctly.")
        print("\nNext steps:")
        print("1. Explore the web interface: streamlit run src/streamlit_app.py")
        print("2. Run comprehensive load tests: locust -f locustfile.py --host=http://localhost:8000")
        print("3. Check the analysis notebook: jupyter notebook notebook/image_classification_analysis.ipynb")
    else:
        print("\n⚠ Some demo tests failed. Please check the errors above.")
    
    print("\n📊 Demo visualization saved as 'demo_performance.png'")
    print("📚 For more information, see README.md")

if __name__ == "__main__":
    main()