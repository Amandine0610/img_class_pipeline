#!/bin/bash

# ML Image Classification Pipeline Setup Script
# This script sets up the development environment and initializes the project

set -e  # Exit on any error

echo "🚀 Setting up ML Image Classification Pipeline..."

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if Python is installed
check_python() {
    print_status "Checking Python installation..."
    if command -v python3 &> /dev/null; then
        PYTHON_VERSION=$(python3 --version | cut -d' ' -f2)
        print_success "Python $PYTHON_VERSION found"
    else
        print_error "Python 3 is not installed. Please install Python 3.9 or higher."
        exit 1
    fi
}

# Check if Docker is installed
check_docker() {
    print_status "Checking Docker installation..."
    if command -v docker &> /dev/null; then
        DOCKER_VERSION=$(docker --version | cut -d' ' -f3 | cut -d',' -f1)
        print_success "Docker $DOCKER_VERSION found"
        
        # Check if Docker Compose is available
        if command -v docker-compose &> /dev/null; then
            COMPOSE_VERSION=$(docker-compose --version | cut -d' ' -f3 | cut -d',' -f1)
            print_success "Docker Compose $COMPOSE_VERSION found"
        else
            print_warning "Docker Compose not found. Some features may not work."
        fi
    else
        print_warning "Docker not found. You can still run the project locally."
    fi
}

# Create virtual environment
setup_venv() {
    print_status "Setting up Python virtual environment..."
    
    if [ ! -d "venv" ]; then
        python3 -m venv venv
        print_success "Virtual environment created"
    else
        print_warning "Virtual environment already exists"
    fi
    
    # Activate virtual environment
    source venv/bin/activate
    
    # Upgrade pip
    pip install --upgrade pip
    
    # Install dependencies
    print_status "Installing Python dependencies..."
    pip install -r requirements.txt
    
    print_success "Dependencies installed"
}

# Create necessary directories
create_directories() {
    print_status "Creating project directories..."
    
    directories=(
        "data/train"
        "data/test"
        "data/new_training"
        "models"
        "logs"
        "nginx/ssl"
        "monitoring"
    )
    
    for dir in "${directories[@]}"; do
        mkdir -p "$dir"
        # Create .gitkeep files for empty directories
        if [ ! "$(ls -A $dir)" ]; then
            touch "$dir/.gitkeep"
        fi
    done
    
    print_success "Directories created"
}

# Download sample data
download_sample_data() {
    print_status "Setting up sample data..."
    
    # Check if data already exists
    if [ -d "data/train" ] && [ "$(ls -A data/train)" ]; then
        print_warning "Training data already exists. Skipping download."
        return
    fi
    
    # Run the preprocessing script to download CIFAR-10
    python3 -c "
import sys
sys.path.append('src')
from preprocessing import download_sample_dataset
download_sample_dataset()
print('Sample dataset downloaded successfully!')
"
    
    print_success "Sample data setup completed"
}

# Initialize Git repository
init_git() {
    print_status "Initializing Git repository..."
    
    if [ ! -d ".git" ]; then
        git init
        git add .
        git commit -m "Initial commit: ML Image Classification Pipeline"
        print_success "Git repository initialized"
    else
        print_warning "Git repository already exists"
    fi
}

# Run initial model training
train_initial_model() {
    print_status "Training initial model (this may take a while)..."
    
    # Check if model already exists
    if [ -f "models/best_model.h5" ]; then
        print_warning "Model already exists. Skipping training."
        return
    fi
    
    # Run training script
    python3 -c "
import sys
sys.path.append('src')
from preprocessing import ImagePreprocessor, download_sample_dataset
from model import ImageClassificationModel
import os

print('Starting model training...')

# Ensure data exists
if not os.path.exists('data/train') or not os.listdir('data/train'):
    print('Downloading sample data...')
    download_sample_dataset()

# Initialize preprocessor
preprocessor = ImagePreprocessor(img_size=(224, 224), normalize=True, augment=True)

# Load data
X_train, X_val, y_train, y_val = preprocessor.load_dataset_from_directory('data/train')

# Create data generators
train_dataset, val_dataset = preprocessor.create_data_generators(
    X_train, y_train, X_val, y_val, batch_size=32
)

# Initialize model
model = ImageClassificationModel(
    num_classes=len(preprocessor.class_names),
    img_size=(224, 224),
    model_type='custom_cnn'
)

# Build and train model
model.build_model()
model.train_model(train_dataset, val_dataset, epochs=10, patience=5)

# Save model and configs
model.save_model('models/best_model.h5', 'models/model_config.json')
preprocessor.save_preprocessing_config('models/preprocessing_config.json')

print('Model training completed!')
"
    
    print_success "Initial model training completed"
}

# Setup development tools
setup_dev_tools() {
    print_status "Setting up development tools..."
    
    # Install additional development dependencies if requirements-dev.txt exists
    if [ -f "requirements-dev.txt" ]; then
        pip install -r requirements-dev.txt
    fi
    
    # Setup pre-commit hooks if available
    if command -v pre-commit &> /dev/null; then
        pre-commit install
        print_success "Pre-commit hooks installed"
    fi
}

# Test the setup
test_setup() {
    print_status "Testing the setup..."
    
    # Test API server startup
    python3 -c "
import sys
sys.path.append('src')
try:
    from prediction import create_prediction_service
    print('✓ Prediction service can be imported')
except Exception as e:
    print(f'✗ Error importing prediction service: {e}')
    sys.exit(1)

try:
    from api.main import app
    print('✓ FastAPI app can be imported')
except Exception as e:
    print(f'✗ Error importing FastAPI app: {e}')
    sys.exit(1)

print('✓ All imports successful')
"
    
    print_success "Setup test completed"
}

# Main setup function
main() {
    echo "🎯 ML Image Classification Pipeline Setup"
    echo "=========================================="
    
    # Run setup steps
    check_python
    check_docker
    create_directories
    setup_venv
    
    # Activate virtual environment for remaining steps
    source venv/bin/activate
    
    download_sample_data
    train_initial_model
    setup_dev_tools
    test_setup
    
    echo ""
    echo "🎉 Setup completed successfully!"
    echo ""
    echo "Next steps:"
    echo "1. Activate the virtual environment: source venv/bin/activate"
    echo "2. Start the API server: cd api && python main.py"
    echo "3. Open your browser to: http://localhost:8000"
    echo "4. Or start with Docker: docker-compose up --build"
    echo ""
    echo "For more information, see the README.md file."
}

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --skip-training)
            SKIP_TRAINING=true
            shift
            ;;
        --skip-data)
            SKIP_DATA=true
            shift
            ;;
        --docker-only)
            DOCKER_ONLY=true
            shift
            ;;
        -h|--help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --skip-training    Skip initial model training"
            echo "  --skip-data        Skip sample data download"
            echo "  --docker-only      Setup for Docker deployment only"
            echo "  -h, --help         Show this help message"
            exit 0
            ;;
        *)
            print_error "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Run main setup
main