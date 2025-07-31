import os
import numpy as np
import pandas as pd
from PIL import Image
import cv2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow.keras.utils import to_categorical
import logging
from typing import Tuple, List, Optional
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ImagePreprocessor:
    """
    A comprehensive image preprocessing class for machine learning pipelines.
    Handles image loading, resizing, normalization, and augmentation.
    """
    
    def __init__(self, img_size: Tuple[int, int] = (224, 224), 
                 normalize: bool = True, augment: bool = False):
        """
        Initialize the preprocessor.
        
        Args:
            img_size: Target image size (height, width)
            normalize: Whether to normalize pixel values to [0, 1]
            augment: Whether to apply data augmentation
        """
        self.img_size = img_size
        self.normalize = normalize
        self.augment = augment
        self.label_encoder = LabelEncoder()
        self.class_names = []
        
    def load_dataset_from_directory(self, data_dir: str, 
                                  validation_split: float = 0.2) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Load images from directory structure where each subdirectory represents a class.
        
        Args:
            data_dir: Path to data directory
            validation_split: Fraction of data to use for validation
            
        Returns:
            Tuple of (X_train, X_val, y_train, y_val)
        """
        logger.info(f"Loading dataset from {data_dir}")
        
        images = []
        labels = []
        
        # Get class names from subdirectories
        self.class_names = [d for d in os.listdir(data_dir) 
                           if os.path.isdir(os.path.join(data_dir, d))]
        self.class_names.sort()
        
        logger.info(f"Found classes: {self.class_names}")
        
        for class_name in self.class_names:
            class_dir = os.path.join(data_dir, class_name)
            class_images = os.listdir(class_dir)
            
            for img_name in class_images:
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                    img_path = os.path.join(class_dir, img_name)
                    try:
                        image = self._load_and_preprocess_image(img_path)
                        images.append(image)
                        labels.append(class_name)
                    except Exception as e:
                        logger.warning(f"Failed to load image {img_path}: {e}")
        
        # Convert to numpy arrays
        X = np.array(images)
        y = np.array(labels)
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        y_categorical = to_categorical(y_encoded)
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y_categorical, test_size=validation_split, 
            random_state=42, stratify=y_encoded
        )
        
        logger.info(f"Dataset loaded: Train shape {X_train.shape}, Val shape {X_val.shape}")
        
        return X_train, X_val, y_train, y_val
    
    def _load_and_preprocess_image(self, img_path: str) -> np.ndarray:
        """
        Load and preprocess a single image.
        
        Args:
            img_path: Path to image file
            
        Returns:
            Preprocessed image as numpy array
        """
        # Load image
        image = cv2.imread(img_path)
        if image is None:
            raise ValueError(f"Could not load image: {img_path}")
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize image
        image = cv2.resize(image, self.img_size)
        
        # Normalize if required
        if self.normalize:
            image = image.astype(np.float32) / 255.0
        
        return image
    
    def preprocess_single_image(self, img_path: str) -> np.ndarray:
        """
        Preprocess a single image for prediction.
        
        Args:
            img_path: Path to image file
            
        Returns:
            Preprocessed image ready for model input
        """
        image = self._load_and_preprocess_image(img_path)
        return np.expand_dims(image, axis=0)  # Add batch dimension
    
    def preprocess_image_array(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess an image array for prediction.
        
        Args:
            image: Image as numpy array
            
        Returns:
            Preprocessed image ready for model input
        """
        # Resize if needed
        if image.shape[:2] != self.img_size:
            image = cv2.resize(image, self.img_size)
        
        # Normalize if required
        if self.normalize:
            image = image.astype(np.float32) / 255.0
        
        return np.expand_dims(image, axis=0)  # Add batch dimension
    
    def create_data_generators(self, X_train: np.ndarray, y_train: np.ndarray,
                             X_val: np.ndarray, y_val: np.ndarray,
                             batch_size: int = 32) -> Tuple[tf.data.Dataset, tf.data.Dataset]:
        """
        Create TensorFlow data generators with optional augmentation.
        
        Args:
            X_train, y_train: Training data and labels
            X_val, y_val: Validation data and labels
            batch_size: Batch size for training
            
        Returns:
            Tuple of (train_dataset, val_dataset)
        """
        # Create datasets
        train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train))
        val_dataset = tf.data.Dataset.from_tensor_slices((X_val, y_val))
        
        # Apply augmentation to training data if enabled
        if self.augment:
            train_dataset = train_dataset.map(
                self._augment_image, num_parallel_calls=tf.data.AUTOTUNE
            )
        
        # Batch and prefetch
        train_dataset = train_dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
        val_dataset = val_dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
        
        return train_dataset, val_dataset
    
    def _augment_image(self, image: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        """
        Apply data augmentation to an image.
        
        Args:
            image: Input image tensor
            label: Image label tensor
            
        Returns:
            Augmented image and unchanged label
        """
        # Random horizontal flip
        image = tf.image.random_flip_left_right(image)
        
        # Random rotation
        image = tf.image.rot90(image, k=tf.random.uniform([], 0, 4, dtype=tf.int32))
        
        # Random brightness and contrast
        image = tf.image.random_brightness(image, max_delta=0.1)
        image = tf.image.random_contrast(image, lower=0.9, upper=1.1)
        
        # Ensure values stay in valid range
        image = tf.clip_by_value(image, 0.0, 1.0)
        
        return image, label
    
    def save_preprocessing_config(self, config_path: str):
        """
        Save preprocessing configuration and label encoder.
        
        Args:
            config_path: Path to save configuration
        """
        config = {
            'img_size': self.img_size,
            'normalize': self.normalize,
            'augment': self.augment,
            'class_names': self.class_names,
            'label_classes': self.label_encoder.classes_.tolist() if hasattr(self.label_encoder, 'classes_') else []
        }
        
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        logger.info(f"Preprocessing config saved to {config_path}")
    
    def load_preprocessing_config(self, config_path: str):
        """
        Load preprocessing configuration and label encoder.
        
        Args:
            config_path: Path to load configuration from
        """
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        self.img_size = tuple(config['img_size'])
        self.normalize = config['normalize']
        self.augment = config['augment']
        self.class_names = config['class_names']
        
        if config['label_classes']:
            self.label_encoder.classes_ = np.array(config['label_classes'])
        
        logger.info(f"Preprocessing config loaded from {config_path}")

def download_sample_dataset():
    """
    Download a sample image dataset for demonstration purposes.
    Using CIFAR-10 dataset as an example.
    """
    logger.info("Downloading sample dataset...")
    
    # Download CIFAR-10 dataset
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    
    # CIFAR-10 class names
    class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                   'dog', 'frog', 'horse', 'ship', 'truck']
    
    # Create directory structure
    base_dir = 'data'
    train_dir = os.path.join(base_dir, 'train')
    test_dir = os.path.join(base_dir, 'test')
    
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)
    
    # Create class directories
    for class_name in class_names:
        os.makedirs(os.path.join(train_dir, class_name), exist_ok=True)
        os.makedirs(os.path.join(test_dir, class_name), exist_ok=True)
    
    # Save training images (subset for faster processing)
    for i in range(min(1000, len(x_train))):  # Save first 1000 images
        class_idx = y_train[i][0]
        class_name = class_names[class_idx]
        
        img = Image.fromarray(x_train[i])
        img_path = os.path.join(train_dir, class_name, f'img_{i}.png')
        img.save(img_path)
    
    # Save test images (subset)
    for i in range(min(200, len(x_test))):  # Save first 200 test images
        class_idx = y_test[i][0]
        class_name = class_names[class_idx]
        
        img = Image.fromarray(x_test[i])
        img_path = os.path.join(test_dir, class_name, f'img_{i}.png')
        img.save(img_path)
    
    logger.info("Sample dataset downloaded and organized!")
    return train_dir, test_dir

if __name__ == "__main__":
    # Example usage
    train_dir, test_dir = download_sample_dataset()
    
    # Initialize preprocessor
    preprocessor = ImagePreprocessor(img_size=(224, 224), normalize=True, augment=True)
    
    # Load and preprocess dataset
    X_train, X_val, y_train, y_val = preprocessor.load_dataset_from_directory(train_dir)
    
    # Create data generators
    train_dataset, val_dataset = preprocessor.create_data_generators(
        X_train, y_train, X_val, y_val, batch_size=32
    )
    
    # Save configuration
    preprocessor.save_preprocessing_config('models/preprocessing_config.json')
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Validation data shape: {X_val.shape}")
    print(f"Number of classes: {len(preprocessor.class_names)}")
    print(f"Class names: {preprocessor.class_names}")