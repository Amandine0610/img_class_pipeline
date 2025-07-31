import os
import numpy as np
import cv2
from PIL import Image
import tensorflow as tf
from typing import Dict, List, Optional, Union
import logging
import json
import time
from datetime import datetime
import base64
import io

from preprocessing import ImagePreprocessor
from model import ImageClassificationModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PredictionService:
    """
    A service class for handling image predictions with caching and batch processing capabilities.
    """
    
    def __init__(self, model_path: str, config_path: str, preprocessing_config_path: str):
        """
        Initialize the prediction service.
        
        Args:
            model_path: Path to the trained model
            config_path: Path to the model configuration
            preprocessing_config_path: Path to the preprocessing configuration
        """
        self.model_path = model_path
        self.config_path = config_path
        self.preprocessing_config_path = preprocessing_config_path
        
        # Initialize components
        self.model = None
        self.preprocessor = None
        self.class_names = []
        self.is_loaded = False
        
        # Performance tracking
        self.prediction_count = 0
        self.total_prediction_time = 0.0
        self.prediction_cache = {}
        
        # Load model and preprocessor
        self.load_model_and_preprocessor()
    
    def load_model_and_preprocessor(self):
        """Load the trained model and preprocessor."""
        try:
            logger.info("Loading model and preprocessor...")
            
            # Initialize and load preprocessor
            self.preprocessor = ImagePreprocessor()
            self.preprocessor.load_preprocessing_config(self.preprocessing_config_path)
            self.class_names = self.preprocessor.class_names
            
            # Initialize and load model
            self.model = ImageClassificationModel(
                num_classes=len(self.class_names),
                img_size=self.preprocessor.img_size
            )
            self.model.load_model(self.model_path, self.config_path)
            
            self.is_loaded = True
            logger.info(f"Model and preprocessor loaded successfully. Classes: {self.class_names}")
            
        except Exception as e:
            logger.error(f"Failed to load model and preprocessor: {e}")
            self.is_loaded = False
            raise
    
    def predict_from_path(self, image_path: str, return_probabilities: bool = False) -> Dict:
        """
        Make prediction from image file path.
        
        Args:
            image_path: Path to the image file
            return_probabilities: Whether to return all class probabilities
            
        Returns:
            Prediction results dictionary
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Please check model files.")
        
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")
        
        start_time = time.time()
        
        try:
            # Preprocess image
            processed_image = self.preprocessor.preprocess_single_image(image_path)
            
            # Make prediction
            prediction_result = self.model.predict_single(processed_image, self.class_names)
            
            # Add probabilities if requested
            if return_probabilities:
                prediction = self.model.model.predict(processed_image, verbose=0)
                all_probabilities = {
                    class_name: float(prob) 
                    for class_name, prob in zip(self.class_names, prediction[0])
                }
                prediction_result['all_probabilities'] = all_probabilities
            
            # Update performance metrics
            prediction_time = time.time() - start_time
            self.prediction_count += 1
            self.total_prediction_time += prediction_time
            
            prediction_result['inference_time'] = prediction_time
            prediction_result['image_path'] = image_path
            
            logger.info(f"Prediction completed for {image_path}: {prediction_result['predicted_class']} "
                       f"({prediction_result['confidence']:.3f}) in {prediction_time:.3f}s")
            
            return prediction_result
            
        except Exception as e:
            logger.error(f"Prediction failed for {image_path}: {e}")
            raise
    
    def predict_from_array(self, image_array: np.ndarray, return_probabilities: bool = False) -> Dict:
        """
        Make prediction from image array.
        
        Args:
            image_array: Image as numpy array
            return_probabilities: Whether to return all class probabilities
            
        Returns:
            Prediction results dictionary
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Please check model files.")
        
        start_time = time.time()
        
        try:
            # Preprocess image
            processed_image = self.preprocessor.preprocess_image_array(image_array)
            
            # Make prediction
            prediction_result = self.model.predict_single(processed_image, self.class_names)
            
            # Add probabilities if requested
            if return_probabilities:
                prediction = self.model.model.predict(processed_image, verbose=0)
                all_probabilities = {
                    class_name: float(prob) 
                    for class_name, prob in zip(self.class_names, prediction[0])
                }
                prediction_result['all_probabilities'] = all_probabilities
            
            # Update performance metrics
            prediction_time = time.time() - start_time
            self.prediction_count += 1
            self.total_prediction_time += prediction_time
            
            prediction_result['inference_time'] = prediction_time
            prediction_result['image_shape'] = image_array.shape
            
            logger.info(f"Prediction completed: {prediction_result['predicted_class']} "
                       f"({prediction_result['confidence']:.3f}) in {prediction_time:.3f}s")
            
            return prediction_result
            
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            raise
    
    def predict_from_base64(self, base64_string: str, return_probabilities: bool = False) -> Dict:
        """
        Make prediction from base64 encoded image.
        
        Args:
            base64_string: Base64 encoded image string
            return_probabilities: Whether to return all class probabilities
            
        Returns:
            Prediction results dictionary
        """
        try:
            # Decode base64 string
            image_data = base64.b64decode(base64_string)
            image = Image.open(io.BytesIO(image_data))
            image_array = np.array(image)
            
            # Convert to RGB if needed
            if len(image_array.shape) == 3 and image_array.shape[2] == 4:
                image_array = cv2.cvtColor(image_array, cv2.COLOR_RGBA2RGB)
            elif len(image_array.shape) == 2:
                image_array = cv2.cvtColor(image_array, cv2.COLOR_GRAY2RGB)
            
            return self.predict_from_array(image_array, return_probabilities)
            
        except Exception as e:
            logger.error(f"Failed to process base64 image: {e}")
            raise
    
    def predict_batch(self, image_paths: List[str], batch_size: int = 32) -> List[Dict]:
        """
        Make predictions on a batch of images.
        
        Args:
            image_paths: List of image file paths
            batch_size: Batch size for processing
            
        Returns:
            List of prediction results
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Please check model files.")
        
        logger.info(f"Processing batch of {len(image_paths)} images...")
        
        results = []
        start_time = time.time()
        
        # Process images in batches
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i + batch_size]
            batch_images = []
            valid_paths = []
            
            # Load and preprocess batch
            for path in batch_paths:
                try:
                    if os.path.exists(path):
                        processed_image = self.preprocessor.preprocess_single_image(path)
                        batch_images.append(processed_image[0])  # Remove batch dimension
                        valid_paths.append(path)
                    else:
                        logger.warning(f"Image not found: {path}")
                        results.append({
                            'image_path': path,
                            'error': 'File not found',
                            'predicted_class': None,
                            'confidence': 0.0
                        })
                except Exception as e:
                    logger.error(f"Failed to process {path}: {e}")
                    results.append({
                        'image_path': path,
                        'error': str(e),
                        'predicted_class': None,
                        'confidence': 0.0
                    })
            
            if batch_images:
                # Convert to numpy array and predict
                batch_array = np.array(batch_images)
                predictions = self.model.model.predict(batch_array, verbose=0)
                
                # Process predictions
                for j, (path, prediction) in enumerate(zip(valid_paths, predictions)):
                    predicted_class_idx = np.argmax(prediction)
                    confidence = float(prediction[predicted_class_idx])
                    
                    # Get top 3 predictions
                    top_3_idx = np.argsort(prediction)[-3:][::-1]
                    top_3_predictions = [
                        {
                            'class': self.class_names[idx],
                            'confidence': float(prediction[idx])
                        }
                        for idx in top_3_idx
                    ]
                    
                    results.append({
                        'image_path': path,
                        'predicted_class': self.class_names[predicted_class_idx],
                        'confidence': confidence,
                        'top_3_predictions': top_3_predictions,
                        'prediction_time': datetime.now().isoformat()
                    })
        
        batch_time = time.time() - start_time
        self.prediction_count += len([r for r in results if 'error' not in r])
        self.total_prediction_time += batch_time
        
        logger.info(f"Batch prediction completed in {batch_time:.3f}s. "
                   f"Average time per image: {batch_time/len(image_paths):.3f}s")
        
        return results
    
    def get_performance_stats(self) -> Dict:
        """
        Get performance statistics for the prediction service.
        
        Returns:
            Performance statistics dictionary
        """
        avg_prediction_time = (
            self.total_prediction_time / self.prediction_count 
            if self.prediction_count > 0 else 0
        )
        
        return {
            'total_predictions': self.prediction_count,
            'total_prediction_time': self.total_prediction_time,
            'average_prediction_time': avg_prediction_time,
            'predictions_per_second': 1.0 / avg_prediction_time if avg_prediction_time > 0 else 0,
            'model_loaded': self.is_loaded,
            'class_count': len(self.class_names),
            'class_names': self.class_names
        }
    
    def health_check(self) -> Dict:
        """
        Perform a health check on the prediction service.
        
        Returns:
            Health check results
        """
        health_status = {
            'status': 'healthy' if self.is_loaded else 'unhealthy',
            'model_loaded': self.is_loaded,
            'timestamp': datetime.now().isoformat(),
            'model_path': self.model_path,
            'config_path': self.config_path,
            'preprocessing_config_path': self.preprocessing_config_path
        }
        
        if self.is_loaded:
            health_status.update({
                'num_classes': len(self.class_names),
                'class_names': self.class_names,
                'image_size': self.preprocessor.img_size,
                'model_type': self.model.model_type
            })
        
        return health_status
    
    def reload_model(self):
        """Reload the model and preprocessor."""
        logger.info("Reloading model and preprocessor...")
        self.is_loaded = False
        self.load_model_and_preprocessor()
    
    def clear_cache(self):
        """Clear the prediction cache."""
        self.prediction_cache.clear()
        logger.info("Prediction cache cleared.")
    
    def reset_stats(self):
        """Reset performance statistics."""
        self.prediction_count = 0
        self.total_prediction_time = 0.0
        logger.info("Performance statistics reset.")

class ModelMonitor:
    """
    Monitor class for tracking model performance and triggering retraining.
    """
    
    def __init__(self, prediction_service: PredictionService, 
                 confidence_threshold: float = 0.8, 
                 low_confidence_limit: int = 100):
        """
        Initialize the model monitor.
        
        Args:
            prediction_service: The prediction service to monitor
            confidence_threshold: Threshold below which predictions are considered low confidence
            low_confidence_limit: Number of low confidence predictions before triggering retraining
        """
        self.prediction_service = prediction_service
        self.confidence_threshold = confidence_threshold
        self.low_confidence_limit = low_confidence_limit
        
        self.low_confidence_count = 0
        self.total_predictions = 0
        self.monitoring_data = []
        
    def log_prediction(self, prediction_result: Dict):
        """
        Log a prediction result for monitoring.
        
        Args:
            prediction_result: Result from prediction service
        """
        self.total_predictions += 1
        confidence = prediction_result.get('confidence', 0.0)
        
        if confidence < self.confidence_threshold:
            self.low_confidence_count += 1
        
        # Store monitoring data
        self.monitoring_data.append({
            'timestamp': datetime.now().isoformat(),
            'confidence': confidence,
            'predicted_class': prediction_result.get('predicted_class'),
            'inference_time': prediction_result.get('inference_time', 0.0)
        })
        
        # Keep only recent data (last 1000 predictions)
        if len(self.monitoring_data) > 1000:
            self.monitoring_data = self.monitoring_data[-1000:]
    
    def should_retrain(self) -> bool:
        """
        Check if model should be retrained based on monitoring criteria.
        
        Returns:
            True if retraining is recommended
        """
        if self.total_predictions < 50:  # Need minimum predictions to assess
            return False
        
        low_confidence_ratio = self.low_confidence_count / self.total_predictions
        
        # Trigger retraining if too many low confidence predictions
        if self.low_confidence_count >= self.low_confidence_limit:
            logger.warning(f"Low confidence predictions: {self.low_confidence_count}/{self.total_predictions} "
                          f"({low_confidence_ratio:.2%}). Retraining recommended.")
            return True
        
        return False
    
    def get_monitoring_stats(self) -> Dict:
        """
        Get monitoring statistics.
        
        Returns:
            Monitoring statistics dictionary
        """
        if not self.monitoring_data:
            return {
                'total_predictions': 0,
                'low_confidence_count': 0,
                'low_confidence_ratio': 0.0,
                'average_confidence': 0.0,
                'average_inference_time': 0.0,
                'should_retrain': False
            }
        
        confidences = [d['confidence'] for d in self.monitoring_data]
        inference_times = [d['inference_time'] for d in self.monitoring_data if d['inference_time'] > 0]
        
        return {
            'total_predictions': self.total_predictions,
            'low_confidence_count': self.low_confidence_count,
            'low_confidence_ratio': self.low_confidence_count / max(self.total_predictions, 1),
            'average_confidence': np.mean(confidences),
            'confidence_std': np.std(confidences),
            'average_inference_time': np.mean(inference_times) if inference_times else 0.0,
            'should_retrain': self.should_retrain(),
            'confidence_threshold': self.confidence_threshold,
            'low_confidence_limit': self.low_confidence_limit
        }
    
    def reset_monitoring(self):
        """Reset monitoring statistics."""
        self.low_confidence_count = 0
        self.total_predictions = 0
        self.monitoring_data = []
        logger.info("Monitoring statistics reset.")

def create_prediction_service(model_path: str = "models/best_model.h5",
                            config_path: str = "models/model_config.json",
                            preprocessing_config_path: str = "models/preprocessing_config.json") -> PredictionService:
    """
    Factory function to create a prediction service.
    
    Args:
        model_path: Path to the trained model
        config_path: Path to the model configuration
        preprocessing_config_path: Path to the preprocessing configuration
        
    Returns:
        Initialized prediction service
    """
    return PredictionService(model_path, config_path, preprocessing_config_path)

if __name__ == "__main__":
    # Example usage
    try:
        # Create prediction service
        service = create_prediction_service()
        
        # Perform health check
        health = service.health_check()
        print("Health Check:", json.dumps(health, indent=2))
        
        # Get performance stats
        stats = service.get_performance_stats()
        print("Performance Stats:", json.dumps(stats, indent=2))
        
        print("Prediction service initialized successfully!")
        
    except Exception as e:
        print(f"Failed to initialize prediction service: {e}")