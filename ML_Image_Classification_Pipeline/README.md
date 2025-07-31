# ML Image Classification Pipeline

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow 2.15+](https://img.shields.io/badge/tensorflow-2.15+-orange.svg)](https://tensorflow.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/docker-ready-blue.svg)](https://www.docker.com/)

A comprehensive end-to-end machine learning pipeline for image classification with deployment, monitoring, and automated retraining capabilities.

## 🚀 Features

### Core ML Pipeline
- **Multi-Architecture Support**: Custom CNN, MobileNetV2, ResNet50, VGG16
- **Advanced Preprocessing**: Image augmentation, normalization, resizing
- **Comprehensive Evaluation**: Accuracy, precision, recall, F1-score, confusion matrix
- **Model Persistence**: Save/load trained models with configurations

### Production-Ready API
- **FastAPI Backend**: High-performance async API with automatic documentation
- **Multiple Prediction Modes**: Single image, batch processing, base64 encoding
- **File Upload Support**: ZIP archives and individual images
- **Health Monitoring**: Real-time service health checks

### Web Dashboard
- **Interactive UI**: Modern responsive dashboard with drag-and-drop uploads
- **Real-time Monitoring**: Live performance metrics and visualizations
- **Batch Processing**: Multiple image upload and processing
- **Training Data Management**: Upload new training data by class

### Monitoring & Retraining
- **Performance Tracking**: Confidence scores, response times, error rates
- **Automated Triggers**: Smart retraining recommendations
- **Background Processing**: Non-blocking model retraining
- **Model Versioning**: Track multiple model versions

### Deployment & Scaling
- **Docker Support**: Full containerization with docker-compose
- **Load Balancing**: Nginx reverse proxy configuration
- **Load Testing**: Comprehensive Locust test suite
- **Cloud Ready**: Deployable on any cloud platform

## 📋 Requirements

- Python 3.9+
- TensorFlow 2.15+
- FastAPI 0.104+
- Docker & Docker Compose (for containerized deployment)
- 4GB+ RAM recommended
- GPU support optional but recommended for training

## 🛠️ Installation

### Option 1: Local Development Setup

1. **Clone the repository**
```bash
git clone <your-repo-url>
cd ML_Image_Classification_Pipeline
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Run the training notebook**
```bash
cd notebook
jupyter notebook ML_Image_Classification_Pipeline.ipynb
```

5. **Start the API server**
```bash
cd api
python main.py
```

6. **Access the dashboard**
Open http://localhost:8000 in your browser

### Option 2: Docker Deployment

1. **Clone and build**
```bash
git clone <your-repo-url>
cd ML_Image_Classification_Pipeline
docker-compose up --build
```

2. **Access services**
- Dashboard: http://localhost
- API Documentation: http://localhost/docs
- Monitoring: http://localhost:9090

## 📊 Usage

### Training a Model

1. **Run the Jupyter notebook** to train your model:
```bash
jupyter notebook notebook/ML_Image_Classification_Pipeline.ipynb
```

2. **Follow the notebook sections**:
   - Data acquisition and preprocessing
   - Model architecture selection
   - Training with early stopping
   - Comprehensive evaluation
   - Model saving and configuration

### Making Predictions

#### Via Web Dashboard
1. Open http://localhost:8000
2. Drag and drop images or click to upload
3. View predictions with confidence scores
4. Use batch processing for multiple images

#### Via API
```python
import requests

# Single image prediction
with open('image.jpg', 'rb') as f:
    response = requests.post(
        'http://localhost:8000/predict',
        files={'file': f}
    )
    result = response.json()
    print(f"Prediction: {result['predicted_class']}")
    print(f"Confidence: {result['confidence']:.3f}")

# Batch prediction
files = [
    ('files', open('image1.jpg', 'rb')),
    ('files', open('image2.jpg', 'rb'))
]
response = requests.post(
    'http://localhost:8000/batch-predict',
    files=files
)
results = response.json()
```

#### Via cURL
```bash
# Single prediction
curl -X POST "http://localhost:8000/predict" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@image.jpg"

# Health check
curl http://localhost:8000/health

# Model statistics
curl http://localhost:8000/stats
```

### Model Retraining

#### Upload New Training Data
1. **Via Dashboard**: Use the "Upload Training Data" section
2. **Via API**:
```python
with open('new_images.zip', 'rb') as f:
    response = requests.post(
        'http://localhost:8000/upload-training-data',
        files={'file': f},
        data={'class_name': 'new_class'}
    )
```

#### Trigger Retraining
```python
# Start retraining
response = requests.post('http://localhost:8000/retrain')

# Monitor progress
status_response = requests.get('http://localhost:8000/retrain-status')
status = status_response.json()
print(f"Status: {status['status']['status']}")
print(f"Progress: {status['status']['progress']}%")
```

### Load Testing

Run performance tests using Locust:

```bash
# Install locust
pip install locust

# Normal load test
locust -f tests/locustfile.py --host=http://localhost:8000 -u 10 -r 2 -t 5m

# Stress test
locust -f tests/locustfile.py --host=http://localhost:8000 -u 100 -r 10 -t 15m

# Web UI mode
locust -f tests/locustfile.py --host=http://localhost:8000
```

## 📁 Project Structure

```
ML_Image_Classification_Pipeline/
│
├── README.md                          # Project documentation
├── requirements.txt                   # Python dependencies
├── Dockerfile                         # Container configuration
├── docker-compose.yml                # Multi-service orchestration
│
├── notebook/                          # Jupyter notebooks
│   └── ML_Image_Classification_Pipeline.ipynb
│
├── src/                              # Core ML modules
│   ├── preprocessing.py              # Data preprocessing pipeline
│   ├── model.py                      # Model architectures and training
│   └── prediction.py                 # Prediction service and monitoring
│
├── api/                              # FastAPI backend
│   └── main.py                       # API server with all endpoints
│
├── ui/                               # Web dashboard
│   └── dashboard.html                # Interactive dashboard UI
│
├── data/                             # Data directories
│   ├── train/                        # Training data
│   ├── test/                         # Test data
│   └── new_training/                 # New training data uploads
│
├── models/                           # Saved models and configs
│   ├── best_model.h5                 # Trained model
│   ├── model_config.json             # Model configuration
│   └── preprocessing_config.json     # Preprocessing settings
│
├── tests/                            # Testing suite
│   └── locustfile.py                 # Load testing configuration
│
├── docker/                           # Docker configurations
├── nginx/                            # Nginx configuration
│   └── nginx.conf                    # Load balancer config
│
└── monitoring/                       # Monitoring configurations
    └── prometheus.yml                # Metrics collection
```

## 🔧 Configuration

### Model Configuration
Edit `src/model.py` to customize:
- Model architecture (CNN, MobileNet, ResNet, VGG)
- Training parameters (epochs, batch size, learning rate)
- Early stopping criteria
- Data augmentation settings

### API Configuration
Edit `api/main.py` to modify:
- Server host and port
- File upload limits
- CORS settings
- Background task configurations

### Docker Configuration
Edit `docker-compose.yml` to adjust:
- Service replicas for scaling
- Resource limits
- Volume mounts
- Environment variables

## 📈 Monitoring

### Performance Metrics
- **Response Time**: Average API response latency
- **Throughput**: Requests per second
- **Accuracy**: Model prediction accuracy
- **Confidence**: Average prediction confidence
- **Error Rate**: Failed prediction percentage

### Health Checks
- Model loading status
- Service availability
- Resource utilization
- Database connectivity (if applicable)

### Retraining Triggers
- Low confidence prediction threshold
- Error rate increase
- Manual trigger via dashboard
- Scheduled retraining (configurable)

## 🚀 Deployment

### Local Development
```bash
# Start development server
cd api && python main.py

# Run with auto-reload
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### Docker Deployment
```bash
# Single container
docker build -t ml-pipeline .
docker run -p 8000:8000 ml-pipeline

# Multi-service with docker-compose
docker-compose up -d
```

### Cloud Deployment

#### AWS ECS/Fargate
1. Build and push image to ECR
2. Create ECS task definition
3. Deploy to Fargate cluster
4. Configure load balancer

#### Google Cloud Run
```bash
# Build and deploy
gcloud builds submit --tag gcr.io/PROJECT_ID/ml-pipeline
gcloud run deploy --image gcr.io/PROJECT_ID/ml-pipeline
```

#### Azure Container Instances
```bash
# Deploy container
az container create --resource-group myResourceGroup \
  --name ml-pipeline --image your-registry/ml-pipeline:latest \
  --ports 8000
```

## 🧪 Testing

### Unit Tests
```bash
# Run all tests
python -m pytest tests/

# Run with coverage
python -m pytest --cov=src tests/
```

### Load Testing
```bash
# Quick load test
locust -f tests/locustfile.py --host=http://localhost:8000 \
       --users 10 --spawn-rate 2 --run-time 2m --headless

# Stress test
locust -f tests/locustfile.py --host=http://localhost:8000 \
       --users 100 --spawn-rate 10 --run-time 10m --headless
```

### API Testing
```bash
# Test all endpoints
curl -X GET http://localhost:8000/health
curl -X GET http://localhost:8000/stats
curl -X POST http://localhost:8000/predict -F "file=@test_image.jpg"
```

## 📝 API Documentation

### Endpoints

#### Core Prediction
- `POST /predict` - Single image prediction
- `POST /predict-base64` - Base64 image prediction
- `POST /batch-predict` - Batch image prediction

#### Model Management
- `GET /health` - Service health check
- `GET /stats` - Performance statistics
- `GET /model-info` - Model information
- `GET /monitoring` - Monitoring data

#### Training & Retraining
- `POST /upload-training-data` - Upload training data
- `POST /retrain` - Trigger model retraining
- `GET /retrain-status` - Retraining progress

#### Utility
- `POST /reset-monitoring` - Reset monitoring stats
- `GET /export-model` - Export model configuration

### Response Formats

#### Prediction Response
```json
{
  "predicted_class": "cat",
  "confidence": 0.9234,
  "top_3_predictions": [
    {"class": "cat", "confidence": 0.9234},
    {"class": "dog", "confidence": 0.0543},
    {"class": "bird", "confidence": 0.0123}
  ],
  "inference_time": 0.045,
  "prediction_time": "2024-01-15T10:30:45"
}
```

#### Health Check Response
```json
{
  "status": "healthy",
  "model_loaded": true,
  "timestamp": "2024-01-15T10:30:45",
  "num_classes": 10,
  "class_names": ["airplane", "automobile", "bird", ...]
}
```

## 🤝 Contributing

1. **Fork the repository**
2. **Create feature branch** (`git checkout -b feature/amazing-feature`)
3. **Commit changes** (`git commit -m 'Add amazing feature'`)
4. **Push to branch** (`git push origin feature/amazing-feature`)
5. **Open Pull Request**

### Development Setup
```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Run pre-commit hooks
pre-commit install

# Run tests before committing
python -m pytest tests/
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **TensorFlow** team for the ML framework
- **FastAPI** team for the excellent web framework
- **CIFAR-10** dataset creators
- **Docker** team for containerization tools
- **Locust** team for load testing framework

## 📞 Support

- **Issues**: [GitHub Issues](https://github.com/your-repo/issues)
- **Discussions**: [GitHub Discussions](https://github.com/your-repo/discussions)
- **Documentation**: [Project Wiki](https://github.com/your-repo/wiki)

## 🗺️ Roadmap

### Version 1.1
- [ ] Model A/B testing
- [ ] Advanced monitoring dashboards
- [ ] Kubernetes deployment configs
- [ ] Model interpretability features

### Version 1.2
- [ ] Multi-model ensemble support
- [ ] Real-time streaming predictions
- [ ] Advanced data drift detection
- [ ] Automated hyperparameter tuning

### Version 2.0
- [ ] Multi-modal support (text + images)
- [ ] Federated learning capabilities
- [ ] Edge deployment optimization
- [ ] Advanced MLOps integration

---

**Built with ❤️ for the African Leadership University Machine Learning Course**

*This project demonstrates a complete end-to-end ML pipeline suitable for production deployment with monitoring, retraining, and scaling capabilities.*