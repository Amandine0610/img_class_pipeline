import os
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image
import io
import base64
from typing import Tuple, List, Dict, Union
import logging
import json
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ImagePredictor:
    """
    A comprehensive image prediction class that handles image preprocessing
    and provides prediction utilities for the trained model.
    """
    
    def __init__(self, model_path: str = None, img_size: Tuple[int, int] = (224, 224)):
        """
        Initialize the image predictor.
        
        Args:
            model_path: Path to the trained model
            img_size: Input image size for preprocessing
        """
        self.img_size = img_size
        self.model = None
        self.class_names = []
        self.model_metadata = {}
        
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
    
    def load_model(self, model_path: str):
        """
        Load a trained model and its metadata.
        
        Args:
            model_path: Path to the saved model
        """
        try:
            # Load the model
            self.model = tf.keras.models.load_model(model_path)
            
            # Load metadata
            metadata_path = model_path.replace('.h5', '_metadata.json')
            if os.path.exists(metadata_path):
                with open(metadata_path, 'r') as f:
                    self.model_metadata = json.load(f)
                
                self.class_names = self.model_metadata.get('class_names', [])
                self.img_size = tuple(self.model_metadata.get('img_size', (224, 224)))
            
            logger.info(f"Model loaded successfully from {model_path}")
            logger.info(f"Model supports {len(self.class_names)} classes: {self.class_names}")
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def preprocess_image(self, image: Union[str, np.ndarray, bytes]) -> np.ndarray:
        """
        Preprocess an image for prediction.
        
        Args:
            image: Image as file path, numpy array, or bytes
            
        Returns:
            Preprocessed image as numpy array
        """
        try:
            # Handle different input types
            if isinstance(image, str):
                # File path
                if os.path.exists(image):
                    img = cv2.imread(image)
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                else:
                    raise FileNotFoundError(f"Image file not found: {image}")
            
            elif isinstance(image, bytes):
                # Bytes data
                img_array = np.frombuffer(image, np.uint8)
                img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            elif isinstance(image, np.ndarray):
                # Numpy array
                if len(image.shape) == 3 and image.shape[2] == 3:
                    img = image
                else:
                    raise ValueError("Image must be a 3-channel RGB image")
            
            else:
                raise ValueError("Unsupported image format")
            
            # Resize image
            img = cv2.resize(img, self.img_size)
            
            # Normalize pixel values
            img = img.astype('float32') / 255.0
            
            # Add batch dimension
            img = np.expand_dims(img, axis=0)
            
            return img
            
        except Exception as e:
            logger.error(f"Error preprocessing image: {e}")
            raise
    
    def predict(self, image: Union[str, np.ndarray, bytes]) -> Dict:
        """
        Make a prediction on a single image.
        
        Args:
            image: Image to predict
            
        Returns:
            Dictionary with prediction results
        """
        if self.model is None:
            raise ValueError("No model loaded!")
        
        try:
            # Preprocess image
            preprocessed_img = self.preprocess_image(image)
            
            # Make prediction
            predictions = self.model.predict(preprocessed_img, verbose=0)
            
            # Get top predictions
            top_indices = np.argsort(predictions[0])[::-1]
            top_predictions = []
            
            for idx in top_indices[:5]:  # Top 5 predictions
                class_name = self.class_names[idx]
                confidence = float(predictions[0][idx])
                top_predictions.append({
                    'class': class_name,
                    'confidence': confidence,
                    'probability': f"{confidence:.4f}"
                })
            
            # Get the best prediction
            best_prediction = top_predictions[0]
            
            result = {
                'prediction': best_prediction['class'],
                'confidence': best_prediction['confidence'],
                'probability': best_prediction['probability'],
                'top_predictions': top_predictions,
                'timestamp': datetime.now().isoformat(),
                'model_info': {
                    'model_type': self.model_metadata.get('model_type', 'unknown'),
                    'num_classes': len(self.class_names),
                    'img_size': self.img_size
                }
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Error making prediction: {e}")
            raise
    
    def predict_batch(self, images: List[Union[str, np.ndarray, bytes]]) -> List[Dict]:
        """
        Make predictions on multiple images.
        
        Args:
            images: List of images to predict
            
        Returns:
            List of prediction results
        """
        if self.model is None:
            raise ValueError("No model loaded!")
        
        results = []
        
        for i, image in enumerate(images):
            try:
                result = self.predict(image)
                result['image_index'] = i
                results.append(result)
            except Exception as e:
                logger.error(f"Error predicting image {i}: {e}")
                results.append({
                    'error': str(e),
                    'image_index': i,
                    'timestamp': datetime.now().isoformat()
                })
        
        return results
    
    def predict_from_base64(self, base64_string: str) -> Dict:
        """
        Make prediction from base64 encoded image.
        
        Args:
            base64_string: Base64 encoded image string
            
        Returns:
            Prediction result dictionary
        """
        try:
            # Decode base64 string
            image_bytes = base64.b64decode(base64_string)
            return self.predict(image_bytes)
        except Exception as e:
            logger.error(f"Error processing base64 image: {e}")
            raise
    
    def get_model_info(self) -> Dict:
        """
        Get information about the loaded model.
        
        Returns:
            Model information dictionary
        """
        if self.model is None:
            return {'error': 'No model loaded'}
        
        info = {
            'model_type': self.model_metadata.get('model_type', 'unknown'),
            'num_classes': len(self.class_names),
            'img_size': self.img_size,
            'class_names': self.class_names,
            'pretrained': self.model_metadata.get('pretrained', False),
            'training_date': self.model_metadata.get('training_date', 'unknown'),
            'total_parameters': self.model.count_params() if self.model else 0
        }
        
        return info
    
    def validate_image(self, image_path: str) -> bool:
        """
        Validate if an image file is suitable for prediction.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            True if image is valid, False otherwise
        """
        try:
            # Check if file exists
            if not os.path.exists(image_path):
                return False
            
            # Check file size (max 10MB)
            file_size = os.path.getsize(image_path)
            if file_size > 10 * 1024 * 1024:  # 10MB
                return False
            
            # Try to load the image
            img = cv2.imread(image_path)
            if img is None:
                return False
            
            # Check if it's a valid image
            if img.size == 0:
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"Error validating image {image_path}: {e}")
            return False
    
    def get_prediction_confidence_level(self, confidence: float) -> str:
        """
        Get a human-readable confidence level.
        
        Args:
            confidence: Confidence score between 0 and 1
            
        Returns:
            Confidence level string
        """
        if confidence >= 0.9:
            return "Very High"
        elif confidence >= 0.8:
            return "High"
        elif confidence >= 0.7:
            return "Medium"
        elif confidence >= 0.6:
            return "Low"
        else:
            return "Very Low"
    
    def format_prediction_result(self, result: Dict) -> Dict:
        """
        Format prediction result for API response.
        
        Args:
            result: Raw prediction result
            
        Returns:
            Formatted result
        """
        if 'error' in result:
            return result
        
        formatted_result = {
            'success': True,
            'prediction': result['prediction'],
            'confidence': result['confidence'],
            'confidence_level': self.get_prediction_confidence_level(result['confidence']),
            'probability': result['probability'],
            'top_predictions': result['top_predictions'],
            'timestamp': result['timestamp'],
            'model_info': result['model_info']
        }
        
        return formatted_result

def create_predictor(model_path: str, img_size: Tuple[int, int] = (224, 224)) -> ImagePredictor:
    """
    Convenience function to create an image predictor.
    
    Args:
        model_path: Path to the trained model
        img_size: Input image size
        
    Returns:
        ImagePredictor instance
    """
    return ImagePredictor(model_path, img_size)

def predict_single_image(model_path: str, image_path: str) -> Dict:
    """
    Make a prediction on a single image file.
    
    Args:
        model_path: Path to the trained model
        image_path: Path to the image file
        
    Returns:
        Prediction result
    """
    predictor = create_predictor(model_path)
    return predictor.predict(image_path)

if __name__ == "__main__":
    # Example usage
    print("Image Prediction Module")
    print("This module provides prediction utilities for trained image classification models.")
    print("Use create_predictor() to instantiate a predictor.")