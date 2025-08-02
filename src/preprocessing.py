import os
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, List, Dict
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ImagePreprocessor:
    """
    A comprehensive image preprocessing class for machine learning pipelines.
    Handles data loading, augmentation, normalization, and visualization.
    """
    
    def __init__(self, img_size: Tuple[int, int] = (224, 224)):
        """
        Initialize the preprocessor with image size.
        
        Args:
            img_size: Tuple of (height, width) for resizing images
        """
        self.img_size = img_size
        self.class_names = []
        self.class_to_idx = {}
        self.idx_to_class = {}
        
    def load_dataset(self, data_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load images from directory structure and prepare for training.
        
        Args:
            data_path: Path to the dataset directory
            
        Returns:
            Tuple of (images, labels) as numpy arrays
        """
        logger.info(f"Loading dataset from {data_path}")
        
        images = []
        labels = []
        
        # Walk through the directory structure
        for class_idx, class_name in enumerate(sorted(os.listdir(data_path))):
            class_path = os.path.join(data_path, class_name)
            
            if os.path.isdir(class_path):
                self.class_names.append(class_name)
                self.class_to_idx[class_name] = class_idx
                self.idx_to_class[class_idx] = class_name
                
                logger.info(f"Processing class: {class_name}")
                
                # Load images from this class
                for img_name in os.listdir(class_path):
                    img_path = os.path.join(class_path, img_name)
                    
                    if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                        try:
                            img = cv2.imread(img_path)
                            if img is not None:
                                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                                img = cv2.resize(img, self.img_size)
                                images.append(img)
                                labels.append(class_idx)
                        except Exception as e:
                            logger.warning(f"Error loading {img_path}: {e}")
        
        logger.info(f"Loaded {len(images)} images from {len(self.class_names)} classes")
        return np.array(images), np.array(labels)
    
    def preprocess_images(self, images: np.ndarray) -> np.ndarray:
        """
        Preprocess images for model training.
        
        Args:
            images: Array of images
            
        Returns:
            Preprocessed images
        """
        # Normalize pixel values to [0, 1]
        images = images.astype('float32') / 255.0
        
        return images
    
    def create_data_generators(self, train_images: np.ndarray, train_labels: np.ndarray,
                             validation_split: float = 0.2) -> Tuple[ImageDataGenerator, ImageDataGenerator]:
        """
        Create data generators for training and validation with augmentation.
        
        Args:
            train_images: Training images
            train_labels: Training labels
            validation_split: Fraction of data to use for validation
            
        Returns:
            Tuple of (train_generator, validation_generator)
        """
        # Convert labels to categorical
        from tensorflow.keras.utils import to_categorical
        train_labels_cat = to_categorical(train_labels, num_classes=len(self.class_names))
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            train_images, train_labels_cat, 
            test_size=validation_split, 
            random_state=42, 
            stratify=train_labels
        )
        
        # Data augmentation for training
        train_datagen = ImageDataGenerator(
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            fill_mode='nearest'
        )
        
        # No augmentation for validation
        val_datagen = ImageDataGenerator()
        
        # Create generators
        train_generator = train_datagen.flow(
            X_train, y_train,
            batch_size=32,
            shuffle=True
        )
        
        val_generator = val_datagen.flow(
            X_val, y_val,
            batch_size=32,
            shuffle=False
        )
        
        logger.info(f"Created data generators with {len(X_train)} training and {len(X_val)} validation samples")
        
        return train_generator, val_generator
    
    def visualize_data_distribution(self, labels: np.ndarray, save_path: str = None):
        """
        Visualize the distribution of classes in the dataset.
        
        Args:
            labels: Array of labels
            save_path: Optional path to save the plot
        """
        plt.figure(figsize=(12, 6))
        
        # Count occurrences of each class
        unique, counts = np.unique(labels, return_counts=True)
        
        # Create bar plot
        plt.subplot(1, 2, 1)
        bars = plt.bar(range(len(unique)), counts)
        plt.title('Class Distribution')
        plt.xlabel('Class Index')
        plt.ylabel('Number of Images')
        
        # Add class names to x-axis
        plt.xticks(range(len(unique)), [self.idx_to_class[i] for i in unique], rotation=45)
        
        # Add value labels on bars
        for bar, count in zip(bars, counts):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    str(count), ha='center', va='bottom')
        
        # Create pie chart
        plt.subplot(1, 2, 2)
        plt.pie(counts, labels=[self.idx_to_class[i] for i in unique], autopct='%1.1f%%')
        plt.title('Class Distribution (%)')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def visualize_sample_images(self, images: np.ndarray, labels: np.ndarray, 
                              num_samples: int = 16, save_path: str = None):
        """
        Visualize sample images from each class.
        
        Args:
            images: Array of images
            labels: Array of labels
            num_samples: Number of samples to display
            save_path: Optional path to save the plot
        """
        plt.figure(figsize=(15, 10))
        
        # Get unique classes
        unique_classes = np.unique(labels)
        
        for i, class_idx in enumerate(unique_classes):
            # Get indices for this class
            class_indices = np.where(labels == class_idx)[0]
            
            # Sample images from this class
            sample_indices = np.random.choice(class_indices, 
                                           size=min(4, len(class_indices)), 
                                           replace=False)
            
            for j, idx in enumerate(sample_indices):
                plt.subplot(4, 4, i * 4 + j + 1)
                plt.imshow(images[idx])
                plt.title(f'{self.idx_to_class[class_idx]}')
                plt.axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def get_dataset_info(self, images: np.ndarray, labels: np.ndarray) -> Dict:
        """
        Get comprehensive information about the dataset.
        
        Args:
            images: Array of images
            labels: Array of labels
            
        Returns:
            Dictionary with dataset information
        """
        info = {
            'total_images': len(images),
            'num_classes': len(self.class_names),
            'image_shape': images[0].shape,
            'class_names': self.class_names,
            'class_distribution': {}
        }
        
        # Calculate class distribution
        unique, counts = np.unique(labels, return_counts=True)
        for class_idx, count in zip(unique, counts):
            info['class_distribution'][self.idx_to_class[class_idx]] = int(count)
        
        return info
    
    def save_preprocessing_info(self, info: Dict, save_path: str):
        """
        Save preprocessing information to a JSON file.
        
        Args:
            info: Dataset information dictionary
            save_path: Path to save the JSON file
        """
        import json
        
        # Add preprocessing parameters
        info['preprocessing'] = {
            'img_size': self.img_size,
            'class_to_idx': self.class_to_idx,
            'idx_to_class': self.idx_to_class
        }
        
        with open(save_path, 'w') as f:
            json.dump(info, f, indent=2)
        
        logger.info(f"Saved preprocessing info to {save_path}")

def load_and_preprocess_dataset(data_path: str, img_size: Tuple[int, int] = (224, 224)) -> Tuple[np.ndarray, np.ndarray, ImagePreprocessor]:
    """
    Convenience function to load and preprocess a dataset.
    
    Args:
        data_path: Path to the dataset
        img_size: Image size for resizing
        
    Returns:
        Tuple of (preprocessed_images, labels, preprocessor)
    """
    preprocessor = ImagePreprocessor(img_size)
    
    # Load dataset
    images, labels = preprocessor.load_dataset(data_path)
    
    # Preprocess images
    images = preprocessor.preprocess_images(images)
    
    return images, labels, preprocessor

if __name__ == "__main__":
    # Example usage
    data_path = "data/train"
    
    if os.path.exists(data_path):
        images, labels, preprocessor = load_and_preprocess_dataset(data_path)
        
        # Visualize data
        preprocessor.visualize_data_distribution(labels)
        preprocessor.visualize_sample_images(images, labels)
        
        # Get and print dataset info
        info = preprocessor.get_dataset_info(images, labels)
        print("Dataset Information:")
        for key, value in info.items():
            print(f"{key}: {value}")
    else:
        print(f"Dataset path {data_path} does not exist. Please download the dataset first.")