#!/bin/bash

# ML Image Classification Pipeline Test Runner
# This script runs various tests for the ML pipeline

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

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

# Default values
RUN_UNIT_TESTS=true
RUN_INTEGRATION_TESTS=true
RUN_LOAD_TESTS=false
RUN_API_TESTS=true
LOAD_TEST_DURATION="2m"
LOAD_TEST_USERS=10

# Function to run unit tests
run_unit_tests() {
    print_status "Running unit tests..."
    
    if command -v pytest &> /dev/null; then
        pytest tests/ -v --tb=short
        print_success "Unit tests completed"
    else
        print_warning "pytest not found. Installing..."
        pip install pytest pytest-cov
        pytest tests/ -v --tb=short
        print_success "Unit tests completed"
    fi
}

# Function to run integration tests
run_integration_tests() {
    print_status "Running integration tests..."
    
    # Test model loading and prediction
    python3 -c "
import sys
sys.path.append('src')
import os
import numpy as np
from PIL import Image

try:
    from preprocessing import ImagePreprocessor
    from model import ImageClassificationModel
    from prediction import create_prediction_service
    
    print('✓ All modules imported successfully')
    
    # Test preprocessing
    preprocessor = ImagePreprocessor()
    test_image = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
    processed = preprocessor.preprocess_image_array(test_image)
    assert processed.shape == (1, 224, 224, 3), f'Expected (1, 224, 224, 3), got {processed.shape}'
    print('✓ Preprocessing test passed')
    
    # Test model creation
    model = ImageClassificationModel(num_classes=10)
    keras_model = model.build_model()
    assert keras_model is not None, 'Model creation failed'
    print('✓ Model creation test passed')
    
    print('✓ All integration tests passed')
    
except Exception as e:
    print(f'✗ Integration test failed: {e}')
    sys.exit(1)
"
    
    print_success "Integration tests completed"
}

# Function to run API tests
run_api_tests() {
    print_status "Running API tests..."
    
    # Start API server in background
    print_status "Starting API server..."
    cd api
    python main.py &
    API_PID=$!
    cd ..
    
    # Wait for server to start
    sleep 10
    
    # Test API endpoints
    python3 -c "
import requests
import time
import sys

base_url = 'http://localhost:8000'

try:
    # Test health endpoint
    response = requests.get(f'{base_url}/health', timeout=10)
    if response.status_code == 200:
        print('✓ Health endpoint working')
    else:
        print(f'✗ Health endpoint failed: {response.status_code}')
        sys.exit(1)
    
    # Test stats endpoint
    response = requests.get(f'{base_url}/stats', timeout=10)
    if response.status_code in [200, 503]:  # 503 is OK if model not loaded
        print('✓ Stats endpoint working')
    else:
        print(f'✗ Stats endpoint failed: {response.status_code}')
        sys.exit(1)
    
    # Test model info endpoint
    response = requests.get(f'{base_url}/model-info', timeout=10)
    if response.status_code in [200, 503]:  # 503 is OK if model not loaded
        print('✓ Model info endpoint working')
    else:
        print(f'✗ Model info endpoint failed: {response.status_code}')
        sys.exit(1)
    
    print('✓ All API tests passed')
    
except requests.exceptions.ConnectionError:
    print('✗ Could not connect to API server')
    sys.exit(1)
except Exception as e:
    print(f'✗ API test failed: {e}')
    sys.exit(1)
"
    
    # Stop API server
    kill $API_PID 2>/dev/null || true
    
    print_success "API tests completed"
}

# Function to run load tests
run_load_tests() {
    print_status "Running load tests..."
    
    if ! command -v locust &> /dev/null; then
        print_warning "Locust not found. Installing..."
        pip install locust
    fi
    
    # Start API server in background
    print_status "Starting API server for load testing..."
    cd api
    python main.py &
    API_PID=$!
    cd ..
    
    # Wait for server to start
    sleep 15
    
    # Run load test
    print_status "Running load test with $LOAD_TEST_USERS users for $LOAD_TEST_DURATION..."
    locust -f tests/locustfile.py \
           --host=http://localhost:8000 \
           --users $LOAD_TEST_USERS \
           --spawn-rate 2 \
           --run-time $LOAD_TEST_DURATION \
           --headless \
           --html locust_report.html
    
    # Stop API server
    kill $API_PID 2>/dev/null || true
    
    print_success "Load tests completed. Report saved to locust_report.html"
}

# Function to run Docker tests
run_docker_tests() {
    print_status "Running Docker tests..."
    
    if ! command -v docker &> /dev/null; then
        print_error "Docker not found. Skipping Docker tests."
        return
    fi
    
    # Build Docker image
    print_status "Building Docker image..."
    docker build -t ml-pipeline-test .
    
    # Run container
    print_status "Starting Docker container..."
    docker run -d -p 8001:8000 --name ml-pipeline-test-container ml-pipeline-test
    
    # Wait for container to start
    sleep 20
    
    # Test container health
    if curl -f http://localhost:8001/health > /dev/null 2>&1; then
        print_success "Docker container is healthy"
    else
        print_error "Docker container health check failed"
        docker logs ml-pipeline-test-container
    fi
    
    # Cleanup
    docker stop ml-pipeline-test-container
    docker rm ml-pipeline-test-container
    docker rmi ml-pipeline-test
    
    print_success "Docker tests completed"
}

# Function to generate test report
generate_report() {
    print_status "Generating test report..."
    
    cat > test_report.md << EOF
# Test Report

Generated on: $(date)

## Test Summary

- Unit Tests: $([ "$RUN_UNIT_TESTS" = true ] && echo "✅ PASSED" || echo "⏭️ SKIPPED")
- Integration Tests: $([ "$RUN_INTEGRATION_TESTS" = true ] && echo "✅ PASSED" || echo "⏭️ SKIPPED")
- API Tests: $([ "$RUN_API_TESTS" = true ] && echo "✅ PASSED" || echo "⏭️ SKIPPED")
- Load Tests: $([ "$RUN_LOAD_TESTS" = true ] && echo "✅ PASSED" || echo "⏭️ SKIPPED")

## Environment

- Python Version: $(python3 --version)
- OS: $(uname -s)
- Architecture: $(uname -m)

## Notes

$([ "$RUN_LOAD_TESTS" = true ] && echo "- Load test report available in locust_report.html" || echo "- Load tests were skipped")

EOF
    
    print_success "Test report generated: test_report.md"
}

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --unit-only)
            RUN_UNIT_TESTS=true
            RUN_INTEGRATION_TESTS=false
            RUN_API_TESTS=false
            RUN_LOAD_TESTS=false
            shift
            ;;
        --integration-only)
            RUN_UNIT_TESTS=false
            RUN_INTEGRATION_TESTS=true
            RUN_API_TESTS=false
            RUN_LOAD_TESTS=false
            shift
            ;;
        --api-only)
            RUN_UNIT_TESTS=false
            RUN_INTEGRATION_TESTS=false
            RUN_API_TESTS=true
            RUN_LOAD_TESTS=false
            shift
            ;;
        --load-tests)
            RUN_LOAD_TESTS=true
            shift
            ;;
        --load-users)
            LOAD_TEST_USERS="$2"
            shift 2
            ;;
        --load-duration)
            LOAD_TEST_DURATION="$2"
            shift 2
            ;;
        --skip-unit)
            RUN_UNIT_TESTS=false
            shift
            ;;
        --skip-integration)
            RUN_INTEGRATION_TESTS=false
            shift
            ;;
        --skip-api)
            RUN_API_TESTS=false
            shift
            ;;
        --docker-tests)
            run_docker_tests
            exit 0
            ;;
        -h|--help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --unit-only         Run only unit tests"
            echo "  --integration-only  Run only integration tests"
            echo "  --api-only          Run only API tests"
            echo "  --load-tests        Include load tests"
            echo "  --load-users N      Number of users for load test (default: 10)"
            echo "  --load-duration T   Duration for load test (default: 2m)"
            echo "  --skip-unit         Skip unit tests"
            echo "  --skip-integration  Skip integration tests"
            echo "  --skip-api          Skip API tests"
            echo "  --docker-tests      Run Docker-specific tests"
            echo "  -h, --help          Show this help message"
            exit 0
            ;;
        *)
            print_error "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Main execution
echo "🧪 ML Image Classification Pipeline Test Runner"
echo "==============================================="

# Activate virtual environment if it exists
if [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
    print_status "Virtual environment activated"
fi

# Run selected tests
if [ "$RUN_UNIT_TESTS" = true ]; then
    run_unit_tests
fi

if [ "$RUN_INTEGRATION_TESTS" = true ]; then
    run_integration_tests
fi

if [ "$RUN_API_TESTS" = true ]; then
    run_api_tests
fi

if [ "$RUN_LOAD_TESTS" = true ]; then
    run_load_tests
fi

# Generate report
generate_report

echo ""
print_success "All tests completed successfully! 🎉"
echo ""
echo "Test report available in: test_report.md"
if [ "$RUN_LOAD_TESTS" = true ]; then
    echo "Load test report available in: locust_report.html"
fi