#!/usr/bin/env python3
"""
Test script to verify the ML Pipeline setup.
This script tests all major components of the system.
"""

import os
import sys
import json
import requests
import time
import subprocess
from pathlib import Path

def test_imports():
    """Test if all required modules can be imported."""
    print("Testing imports...")
    
    try:
        import tensorflow as tf
        print(f"✓ TensorFlow {tf.__version__}")
    except ImportError as e:
        print(f"✗ TensorFlow import failed: {e}")
        return False
    
    try:
        import cv2
        print(f"✓ OpenCV {cv2.__version__}")
    except ImportError as e:
        print(f"✗ OpenCV import failed: {e}")
        return False
    
    try:
        import numpy as np
        print(f"✓ NumPy {np.__version__}")
    except ImportError as e:
        print(f"✗ NumPy import failed: {e}")
        return False
    
    try:
        import flask
        print(f"✓ Flask {flask.__version__}")
    except ImportError as e:
        print(f"✗ Flask import failed: {e}")
        return False
    
    try:
        import streamlit
        print(f"✓ Streamlit {streamlit.__version__}")
    except ImportError as e:
        print(f"✗ Streamlit import failed: {e}")
        return False
    
    return True

def test_custom_modules():
    """Test if custom modules can be imported."""
    print("\nTesting custom modules...")
    
    # Add src to path
    sys.path.append('src')
    
    try:
        from preprocessing import ImagePreprocessor
        print("✓ ImagePreprocessor imported")
    except ImportError as e:
        print(f"✗ ImagePreprocessor import failed: {e}")
        return False
    
    try:
        from model import ImageClassifier
        print("✓ ImageClassifier imported")
    except ImportError as e:
        print(f"✗ ImageClassifier import failed: {e}")
        return False
    
    try:
        from prediction import ImagePredictor
        print("✓ ImagePredictor imported")
    except ImportError as e:
        print(f"✗ ImagePredictor import failed: {e}")
        return False
    
    return True

def test_directory_structure():
    """Test if required directories exist."""
    print("\nTesting directory structure...")
    
    required_dirs = [
        'src',
        'data',
        'data/train',
        'data/test',
        'models',
        'notebook',
        'static',
        'static/uploads'
    ]
    
    for dir_path in required_dirs:
        if os.path.exists(dir_path):
            print(f"✓ {dir_path}")
        else:
            print(f"✗ {dir_path} - creating...")
            os.makedirs(dir_path, exist_ok=True)
    
    return True

def test_data_download():
    """Test dataset download functionality."""
    print("\nTesting dataset download...")
    
    try:
        from src.download_dataset import main as download_main
        download_main()
        print("✓ Dataset download completed")
        return True
    except Exception as e:
        print(f"✗ Dataset download failed: {e}")
        return False

def test_model_training():
    """Test model training functionality."""
    print("\nTesting model training...")
    
    # Check if we have data
    if not os.path.exists('data/train') or len(os.listdir('data/train')) == 0:
        print("⚠ No training data found, skipping model training test")
        return True
    
    try:
        from src.train_model import train_model
        success = train_model(
            data_path="data/train",
            model_path="models/test_model.h5",
            epochs=2,  # Very short training for testing
            batch_size=16
        )
        
        if success:
            print("✓ Model training test completed")
            return True
        else:
            print("✗ Model training test failed")
            return False
    except Exception as e:
        print(f"✗ Model training test failed: {e}")
        return False

def test_api_functionality():
    """Test API functionality."""
    print("\nTesting API functionality...")
    
    # Start API server in background
    try:
        import subprocess
        import time
        
        # Start the API server
        process = subprocess.Popen(
            [sys.executable, 'src/app.py'],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        
        # Wait for server to start
        time.sleep(5)
        
        # Test health endpoint
        try:
            response = requests.get('http://localhost:8000/health', timeout=10)
            if response.status_code == 200:
                print("✓ API health check passed")
            else:
                print(f"✗ API health check failed: {response.status_code}")
                return False
        except requests.exceptions.RequestException as e:
            print(f"✗ API health check failed: {e}")
            return False
        
        # Test model info endpoint
        try:
            response = requests.get('http://localhost:8000/model_info', timeout=10)
            if response.status_code == 200:
                print("✓ API model info endpoint working")
            else:
                print(f"⚠ API model info endpoint returned: {response.status_code}")
        except requests.exceptions.RequestException as e:
            print(f"⚠ API model info endpoint failed: {e}")
        
        # Stop the server
        process.terminate()
        process.wait()
        
        return True
        
    except Exception as e:
        print(f"✗ API test failed: {e}")
        return False

def test_streamlit_app():
    """Test Streamlit app functionality."""
    print("\nTesting Streamlit app...")
    
    try:
        import streamlit as st
        from src.streamlit_app import check_api_health
        
        # Test API health check function
        result = check_api_health()
        print(f"✓ Streamlit API health check: {result}")
        
        return True
    except Exception as e:
        print(f"✗ Streamlit test failed: {e}")
        return False

def test_docker_build():
    """Test Docker build."""
    print("\nTesting Docker build...")
    
    try:
        result = subprocess.run(
            ['docker', 'build', '-t', 'ml-pipeline-test', '.'],
            capture_output=True,
            text=True,
            timeout=300
        )
        
        if result.returncode == 0:
            print("✓ Docker build successful")
            return True
        else:
            print(f"✗ Docker build failed: {result.stderr}")
            return False
    except FileNotFoundError:
        print("⚠ Docker not found, skipping Docker test")
        return True
    except subprocess.TimeoutExpired:
        print("✗ Docker build timed out")
        return False
    except Exception as e:
        print(f"✗ Docker test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("=" * 50)
    print("ML PIPELINE SETUP TEST")
    print("=" * 50)
    
    tests = [
        ("Imports", test_imports),
        ("Custom Modules", test_custom_modules),
        ("Directory Structure", test_directory_structure),
        ("Data Download", test_data_download),
        ("Model Training", test_model_training),
        ("API Functionality", test_api_functionality),
        ("Streamlit App", test_streamlit_app),
        ("Docker Build", test_docker_build)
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
    print("\n" + "=" * 50)
    print("TEST SUMMARY")
    print("=" * 50)
    
    passed = 0
    total = len(results)
    
    for test_name, success in results:
        status = "✓ PASS" if success else "✗ FAIL"
        print(f"{test_name}: {status}")
        if success:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The ML Pipeline is ready to use.")
        print("\nNext steps:")
        print("1. Download dataset: python src/download_dataset.py")
        print("2. Train model: python src/train_model.py")
        print("3. Start API: python src/app.py")
        print("4. Start UI: streamlit run src/streamlit_app.py")
        print("5. Run load tests: locust -f locustfile.py --host=http://localhost:8000")
    else:
        print("⚠ Some tests failed. Please check the errors above.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)