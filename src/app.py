import os
import sys
import json
import logging
import threading
import time
from datetime import datetime
from typing import Dict, List, Optional
import base64
import io

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from werkzeug.utils import secure_filename
import numpy as np
import cv2
from PIL import Image

# Add src directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from preprocessing import ImagePreprocessor
from model import ImageClassifier
from prediction import ImagePredictor

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Configuration
UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

# Global variables
predictor = None
model_path = 'models/image_classifier.h5'
training_status = {'status': 'idle', 'progress': 0, 'message': ''}
training_lock = threading.Lock()

def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def load_model():
    """Load the trained model."""
    global predictor
    try:
        if os.path.exists(model_path):
            predictor = ImagePredictor(model_path)
            logger.info("Model loaded successfully")
            return True
        else:
            logger.warning("Model file not found")
            return False
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        return False

def save_uploaded_file(file):
    """Save uploaded file and return the path."""
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{timestamp}_{filename}"
        
        # Create upload directory if it doesn't exist
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        return filepath
    return None

def retrain_model_async(new_data_path: str):
    """Retrain model asynchronously."""
    global training_status, predictor
    
    with training_lock:
        training_status = {'status': 'training', 'progress': 0, 'message': 'Starting training...'}
    
    try:
        # Load and preprocess data
        with training_lock:
            training_status['progress'] = 10
            training_status['message'] = 'Loading and preprocessing data...'
        
        preprocessor = ImagePreprocessor()
        images, labels = preprocessor.load_dataset(new_data_path)
        images = preprocessor.preprocess_images(images)
        
        # Create data generators
        with training_lock:
            training_status['progress'] = 30
            training_status['message'] = 'Creating data generators...'
        
        train_generator, val_generator = preprocessor.create_data_generators(images, labels)
        
        # Create and train model
        with training_lock:
            training_status['progress'] = 50
            training_status['message'] = 'Training model...'
        
        classifier = ImageClassifier(
            num_classes=len(preprocessor.class_names),
            img_size=preprocessor.img_size,
            model_type='custom'
        )
        
        # Set class names
        classifier.class_names = preprocessor.class_names
        
        # Train the model
        history = classifier.train(train_generator, val_generator, epochs=20)
        
        # Save the model
        with training_lock:
            training_status['progress'] = 90
            training_status['message'] = 'Saving model...'
        
        classifier.save_model(model_path)
        
        # Reload the predictor
        predictor = ImagePredictor(model_path)
        
        with training_lock:
            training_status = {
                'status': 'completed',
                'progress': 100,
                'message': 'Training completed successfully!'
            }
        
        logger.info("Model retraining completed successfully")
        
    except Exception as e:
        with training_lock:
            training_status = {
                'status': 'error',
                'progress': 0,
                'message': f'Training failed: {str(e)}'
            }
        logger.error(f"Error during retraining: {e}")

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'model_loaded': predictor is not None
    })

@app.route('/predict', methods=['POST'])
def predict_single():
    """Predict a single image."""
    if predictor is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        # Check if image is in request
        if 'image' not in request.files and 'image_data' not in request.json:
            return jsonify({'error': 'No image provided'}), 400
        
        # Handle file upload
        if 'image' in request.files:
            file = request.files['image']
            if file.filename == '':
                return jsonify({'error': 'No file selected'}), 400
            
            filepath = save_uploaded_file(file)
            if not filepath:
                return jsonify({'error': 'Invalid file type'}), 400
            
            result = predictor.predict(filepath)
            
            # Clean up uploaded file
            os.remove(filepath)
        
        # Handle base64 image data
        elif 'image_data' in request.json:
            image_data = request.json['image_data']
            result = predictor.predict_from_base64(image_data)
        
        else:
            return jsonify({'error': 'No image data provided'}), 400
        
        # Format result
        formatted_result = predictor.format_prediction_result(result)
        return jsonify(formatted_result)
        
    except Exception as e:
        logger.error(f"Error in prediction: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    """Predict multiple images."""
    if predictor is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        if 'images' not in request.files:
            return jsonify({'error': 'No images provided'}), 400
        
        files = request.files.getlist('images')
        if not files:
            return jsonify({'error': 'No files selected'}), 400
        
        results = []
        filepaths = []
        
        for file in files:
            if file.filename == '':
                continue
            
            filepath = save_uploaded_file(file)
            if filepath:
                filepaths.append(filepath)
                try:
                    result = predictor.predict(filepath)
                    results.append(result)
                except Exception as e:
                    results.append({'error': str(e)})
        
        # Clean up uploaded files
        for filepath in filepaths:
            if os.path.exists(filepath):
                os.remove(filepath)
        
        return jsonify({
            'predictions': results,
            'total_images': len(results),
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Error in batch prediction: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/model_info', methods=['GET'])
def get_model_info():
    """Get model information."""
    if predictor is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        info = predictor.get_model_info()
        return jsonify(info)
    except Exception as e:
        logger.error(f"Error getting model info: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/retrain', methods=['POST'])
def trigger_retraining():
    """Trigger model retraining."""
    global training_status
    
    with training_lock:
        if training_status['status'] == 'training':
            return jsonify({'error': 'Training already in progress'}), 409
    
    try:
        # Check if new data is provided
        if 'data' not in request.files:
            return jsonify({'error': 'No training data provided'}), 400
        
        file = request.files['data']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Save uploaded data
        filename = secure_filename(file.filename)
        if not filename.endswith('.zip'):
            return jsonify({'error': 'Please upload a ZIP file containing training data'}), 400
        
        data_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(data_path)
        
        # Extract ZIP file
        import zipfile
        extract_path = os.path.join(app.config['UPLOAD_FOLDER'], 'new_data')
        os.makedirs(extract_path, exist_ok=True)
        
        with zipfile.ZipFile(data_path, 'r') as zip_ref:
            zip_ref.extractall(extract_path)
        
        # Start training in background thread
        training_thread = threading.Thread(
            target=retrain_model_async,
            args=(extract_path,)
        )
        training_thread.start()
        
        # Clean up uploaded file
        os.remove(data_path)
        
        return jsonify({
            'message': 'Retraining started',
            'status': 'training',
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Error triggering retraining: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/training_status', methods=['GET'])
def get_training_status():
    """Get current training status."""
    with training_lock:
        return jsonify(training_status)

@app.route('/upload', methods=['POST'])
def upload_data():
    """Upload training data."""
    try:
        if 'data' not in request.files:
            return jsonify({'error': 'No data file provided'}), 400
        
        file = request.files['data']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        filepath = save_uploaded_file(file)
        if not filepath:
            return jsonify({'error': 'Invalid file type'}), 400
        
        return jsonify({
            'message': 'Data uploaded successfully',
            'filepath': filepath,
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Error uploading data: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/metrics', methods=['GET'])
def get_metrics():
    """Get model performance metrics."""
    if predictor is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        # This would typically load actual metrics from a database or file
        # For now, return placeholder metrics
        metrics = {
            'accuracy': 0.925,
            'precision': 0.918,
            'recall': 0.921,
            'f1_score': 0.919,
            'total_predictions': 1000,
            'last_updated': datetime.now().isoformat()
        }
        
        return jsonify(metrics)
        
    except Exception as e:
        logger.error(f"Error getting metrics: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/docs', methods=['GET'])
def api_docs():
    """API documentation endpoint."""
    docs = {
        'endpoints': {
            'GET /health': 'Health check endpoint',
            'POST /predict': 'Predict a single image (form data with image file)',
            'POST /predict_batch': 'Predict multiple images (form data with multiple image files)',
            'GET /model_info': 'Get model information',
            'POST /retrain': 'Trigger model retraining (form data with ZIP file)',
            'GET /training_status': 'Get current training status',
            'POST /upload': 'Upload training data',
            'GET /metrics': 'Get model performance metrics'
        },
        'example_requests': {
            'single_prediction': {
                'method': 'POST',
                'url': '/predict',
                'data': 'form-data with image file'
            },
            'batch_prediction': {
                'method': 'POST',
                'url': '/predict_batch',
                'data': 'form-data with multiple image files'
            },
            'retrain': {
                'method': 'POST',
                'url': '/retrain',
                'data': 'form-data with ZIP file containing training data'
            }
        }
    }
    
    return jsonify(docs)

if __name__ == '__main__':
    # Load model on startup
    load_model()
    
    # Run the app
    app.run(host='0.0.0.0', port=8000, debug=False)