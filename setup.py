#!/usr/bin/env python3
"""
Setup script for the ML Pipeline project.
This script automates the installation and configuration process.
"""

import os
import sys
import subprocess
import shutil
from pathlib import Path

def run_command(command, description):
    """Run a command and handle errors."""
    print(f"Running: {description}")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✓ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ {description} failed: {e.stderr}")
        return False

def check_python_version():
    """Check if Python version is compatible."""
    print("Checking Python version...")
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print(f"✗ Python {version.major}.{version.minor} is not supported. Please use Python 3.8+")
        return False
    print(f"✓ Python {version.major}.{version.minor}.{version.micro} is compatible")
    return True

def install_dependencies():
    """Install Python dependencies."""
    print("\nInstalling Python dependencies...")
    
    # Upgrade pip
    run_command("pip install --upgrade pip", "Upgrading pip")
    
    # Install requirements
    if os.path.exists("requirements.txt"):
        success = run_command("pip install -r requirements.txt", "Installing requirements")
        if not success:
            print("⚠ Some dependencies may not have installed correctly")
            return False
    else:
        print("⚠ requirements.txt not found")
        return False
    
    return True

def create_directories():
    """Create necessary directories."""
    print("\nCreating directories...")
    
    directories = [
        "data/train",
        "data/test", 
        "models",
        "notebook",
        "static/uploads",
        "logs"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✓ Created {directory}")
    
    return True

def download_dataset():
    """Download the dataset."""
    print("\nDownloading dataset...")
    
    if os.path.exists("src/download_dataset.py"):
        success = run_command("python src/download_dataset.py", "Downloading dataset")
        return success
    else:
        print("⚠ Dataset download script not found")
        return False

def train_model():
    """Train the initial model."""
    print("\nTraining initial model...")
    
    if os.path.exists("src/train_model.py"):
        success = run_command("python src/train_model.py", "Training model")
        return success
    else:
        print("⚠ Model training script not found")
        return False

def test_setup():
    """Run the test suite."""
    print("\nRunning setup tests...")
    
    if os.path.exists("test_setup.py"):
        success = run_command("python test_setup.py", "Running setup tests")
        return success
    else:
        print("⚠ Test script not found")
        return False

def create_startup_scripts():
    """Create startup scripts for easy access."""
    print("\nCreating startup scripts...")
    
    # Create start_api.sh
    api_script = """#!/bin/bash
echo "Starting ML Pipeline API..."
python src/app.py
"""
    
    with open("start_api.sh", "w") as f:
        f.write(api_script)
    
    os.chmod("start_api.sh", 0o755)
    print("✓ Created start_api.sh")
    
    # Create start_ui.sh
    ui_script = """#!/bin/bash
echo "Starting ML Pipeline UI..."
streamlit run src/streamlit_app.py
"""
    
    with open("start_ui.sh", "w") as f:
        f.write(ui_script)
    
    os.chmod("start_ui.sh", 0o755)
    print("✓ Created start_ui.sh")
    
    # Create run_load_test.sh
    load_test_script = """#!/bin/bash
echo "Starting load tests..."
locust -f locustfile.py --host=http://localhost:8000
"""
    
    with open("run_load_test.sh", "w") as f:
        f.write(load_test_script)
    
    os.chmod("run_load_test.sh", 0o755)
    print("✓ Created run_load_test.sh")
    
    return True

def create_docker_compose():
    """Create docker-compose.yml for easy deployment."""
    print("\nCreating docker-compose.yml...")
    
    docker_compose = """version: '3.8'

services:
  ml-pipeline:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./models:/app/models
      - ./data:/app/data
      - ./static:/app/static
    environment:
      - FLASK_ENV=production
    restart: unless-stopped
    
  ml-pipeline-ui:
    build: .
    ports:
      - "8501:8501"
    volumes:
      - ./models:/app/models
      - ./data:/app/data
    command: streamlit run src/streamlit_app.py --server.port 8501 --server.address 0.0.0.0
    depends_on:
      - ml-pipeline
    restart: unless-stopped
"""
    
    with open("docker-compose.yml", "w") as f:
        f.write(docker_compose)
    
    print("✓ Created docker-compose.yml")
    return True

def create_environment_file():
    """Create .env file with configuration."""
    print("\nCreating .env file...")
    
    env_content = """# ML Pipeline Configuration
FLASK_ENV=development
FLASK_DEBUG=True
API_HOST=0.0.0.0
API_PORT=8000
STREAMLIT_PORT=8501

# Model Configuration
MODEL_PATH=models/image_classifier.h5
IMG_SIZE=224,224
MODEL_TYPE=custom

# Data Configuration
DATA_PATH=data
UPLOAD_FOLDER=static/uploads
MAX_FILE_SIZE=16777216

# Logging
LOG_LEVEL=INFO
LOG_FILE=logs/app.log
"""
    
    with open(".env", "w") as f:
        f.write(env_content)
    
    print("✓ Created .env file")
    return True

def main():
    """Main setup function."""
    print("=" * 60)
    print("ML PIPELINE SETUP")
    print("=" * 60)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Install dependencies
    if not install_dependencies():
        print("⚠ Dependency installation had issues")
    
    # Create directories
    if not create_directories():
        print("✗ Failed to create directories")
        sys.exit(1)
    
    # Download dataset
    if not download_dataset():
        print("⚠ Dataset download failed")
    
    # Train model
    if not train_model():
        print("⚠ Model training failed")
    
    # Create startup scripts
    if not create_startup_scripts():
        print("✗ Failed to create startup scripts")
    
    # Create docker-compose
    if not create_docker_compose():
        print("✗ Failed to create docker-compose.yml")
    
    # Create environment file
    if not create_environment_file():
        print("✗ Failed to create .env file")
    
    # Run tests
    if not test_setup():
        print("⚠ Setup tests had issues")
    
    print("\n" + "=" * 60)
    print("SETUP COMPLETED")
    print("=" * 60)
    
    print("\n🎉 ML Pipeline setup completed!")
    print("\nNext steps:")
    print("1. Start the API server:")
    print("   ./start_api.sh")
    print("   or: python src/app.py")
    print("\n2. Start the web interface:")
    print("   ./start_ui.sh")
    print("   or: streamlit run src/streamlit_app.py")
    print("\n3. Run load tests:")
    print("   ./run_load_test.sh")
    print("   or: locust -f locustfile.py --host=http://localhost:8000")
    print("\n4. Use Docker (optional):")
    print("   docker-compose up")
    print("\n5. Access the application:")
    print("   API: http://localhost:8000")
    print("   UI: http://localhost:8501")
    print("   Load Test UI: http://localhost:8089")
    
    print("\n📚 Documentation:")
    print("- README.md: Project overview and setup instructions")
    print("- src/app.py: API endpoints and functionality")
    print("- src/streamlit_app.py: Web interface code")
    print("- notebook/image_classification_analysis.ipynb: Analysis notebook")
    
    print("\n🔧 Troubleshooting:")
    print("- Run: python test_setup.py")
    print("- Check logs in the logs/ directory")
    print("- Verify all dependencies are installed: pip list")

if __name__ == "__main__":
    main()