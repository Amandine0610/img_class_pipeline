import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.applications import VGG16, ResNet50, MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd
from typing import Tuple, Dict, List, Optional
import logging
import json
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ImageClassifier:
    """
    A comprehensive image classification model with multiple architecture options,
    training capabilities, and evaluation functions.
    """
    
    def __init__(self, num_classes: int, img_size: Tuple[int, int] = (224, 224), 
                 model_type: str = 'custom', pretrained: bool = True):
        """
        Initialize the image classifier.
        
        Args:
            num_classes: Number of classes to predict
            img_size: Input image size (height, width)
            model_type: Type of model ('custom', 'vgg16', 'resnet50', 'mobilenet')
            pretrained: Whether to use pretrained weights
        """
        self.num_classes = num_classes
        self.img_size = img_size
        self.model_type = model_type
        self.pretrained = pretrained
        self.model = None
        self.history = None
        self.class_names = []
        
    def build_custom_model(self) -> keras.Model:
        """
        Build a custom CNN architecture.
        
        Returns:
            Compiled Keras model
        """
        model = models.Sequential([
            # First Convolutional Block
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=(*self.img_size, 3)),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Second Convolutional Block
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Third Convolutional Block
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Fourth Convolutional Block
            layers.Conv2D(256, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Flatten and Dense Layers
            layers.Flatten(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        return model
    
    def build_pretrained_model(self, base_model_name: str) -> keras.Model:
        """
        Build a model using pretrained architectures.
        
        Args:
            base_model_name: Name of the pretrained model
            
        Returns:
            Compiled Keras model
        """
        # Define base models
        base_models = {
            'vgg16': VGG16,
            'resnet50': ResNet50,
            'mobilenet': MobileNetV2
        }
        
        if base_model_name not in base_models:
            raise ValueError(f"Unsupported model type: {base_model_name}")
        
        # Load base model
        base_model = base_models[base_model_name](
            weights='imagenet' if self.pretrained else None,
            include_top=False,
            input_shape=(*self.img_size, 3)
        )
        
        # Freeze base model layers
        base_model.trainable = False
        
        # Create the full model
        model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        return model
    
    def build_model(self) -> keras.Model:
        """
        Build the model based on the specified architecture.
        
        Returns:
            Compiled Keras model
        """
        logger.info(f"Building {self.model_type} model for {self.num_classes} classes")
        
        if self.model_type == 'custom':
            model = self.build_custom_model()
        else:
            model = self.build_pretrained_model(self.model_type)
        
        # Compile the model
        model.compile(
            optimizer=optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_3_accuracy']
        )
        
        self.model = model
        logger.info(f"Model built successfully. Total parameters: {model.count_params():,}")
        
        return model
    
    def train(self, train_generator: ImageDataGenerator, val_generator: ImageDataGenerator,
              epochs: int = 50, batch_size: int = 32, callbacks_list: List = None) -> Dict:
        """
        Train the model.
        
        Args:
            train_generator: Training data generator
            val_generator: Validation data generator
            epochs: Number of training epochs
            batch_size: Batch size for training
            callbacks_list: List of Keras callbacks
            
        Returns:
            Training history dictionary
        """
        if self.model is None:
            self.build_model()
        
        # Default callbacks
        if callbacks_list is None:
            callbacks_list = [
                callbacks.EarlyStopping(
                    monitor='val_loss',
                    patience=10,
                    restore_best_weights=True
                ),
                callbacks.ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=5,
                    min_lr=1e-7
                ),
                callbacks.ModelCheckpoint(
                    'models/best_model.h5',
                    monitor='val_accuracy',
                    save_best_only=True,
                    verbose=1
                )
            ]
        
        logger.info("Starting model training...")
        
        # Train the model
        self.history = self.model.fit(
            train_generator,
            epochs=epochs,
            validation_data=val_generator,
            callbacks=callbacks_list,
            verbose=1
        )
        
        logger.info("Training completed!")
        
        return self.history.history
    
    def evaluate(self, test_generator: ImageDataGenerator) -> Dict:
        """
        Evaluate the model on test data.
        
        Args:
            test_generator: Test data generator
            
        Returns:
            Evaluation results dictionary
        """
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        logger.info("Evaluating model...")
        
        # Get predictions
        predictions = self.model.predict(test_generator)
        y_pred = np.argmax(predictions, axis=1)
        y_true = test_generator.classes
        
        # Calculate metrics
        test_loss, test_accuracy, test_top3_accuracy = self.model.evaluate(test_generator, verbose=0)
        
        # Classification report
        report = classification_report(y_true, y_pred, target_names=self.class_names, output_dict=True)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        results = {
            'test_loss': test_loss,
            'test_accuracy': test_accuracy,
            'test_top3_accuracy': test_top3_accuracy,
            'classification_report': report,
            'confusion_matrix': cm,
            'predictions': predictions,
            'y_pred': y_pred,
            'y_true': y_true
        }
        
        logger.info(f"Test Accuracy: {test_accuracy:.4f}")
        logger.info(f"Test Top-3 Accuracy: {test_top3_accuracy:.4f}")
        
        return results
    
    def plot_training_history(self, save_path: str = None):
        """
        Plot training history.
        
        Args:
            save_path: Optional path to save the plot
        """
        if self.history is None:
            logger.warning("No training history available!")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy
        axes[0, 0].plot(self.history.history['accuracy'], label='Training Accuracy')
        axes[0, 0].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Loss
        axes[0, 1].plot(self.history.history['loss'], label='Training Loss')
        axes[0, 1].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Top-3 Accuracy
        if 'top_3_accuracy' in self.history.history:
            axes[1, 0].plot(self.history.history['top_3_accuracy'], label='Training Top-3 Accuracy')
            axes[1, 0].plot(self.history.history['val_top_3_accuracy'], label='Validation Top-3 Accuracy')
            axes[1, 0].set_title('Model Top-3 Accuracy')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Top-3 Accuracy')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        
        # Learning Rate
        if 'lr' in self.history.history:
            axes[1, 1].plot(self.history.history['lr'])
            axes[1, 1].set_title('Learning Rate')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Learning Rate')
            axes[1, 1].set_yscale('log')
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_confusion_matrix(self, cm: np.ndarray, save_path: str = None):
        """
        Plot confusion matrix.
        
        Args:
            cm: Confusion matrix
            save_path: Optional path to save the plot
        """
        plt.figure(figsize=(10, 8))
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names)
        
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def predict_single(self, image: np.ndarray) -> Tuple[str, float]:
        """
        Predict a single image.
        
        Args:
            image: Preprocessed image array
            
        Returns:
            Tuple of (predicted_class, confidence)
        """
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        # Ensure image is in the right format
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)
        
        # Make prediction
        prediction = self.model.predict(image, verbose=0)
        predicted_class_idx = np.argmax(prediction[0])
        confidence = float(prediction[0][predicted_class_idx])
        
        predicted_class = self.class_names[predicted_class_idx]
        
        return predicted_class, confidence
    
    def predict_batch(self, images: np.ndarray) -> List[Tuple[str, float]]:
        """
        Predict multiple images.
        
        Args:
            images: Batch of preprocessed images
            
        Returns:
            List of (predicted_class, confidence) tuples
        """
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        predictions = self.model.predict(images, verbose=0)
        results = []
        
        for pred in predictions:
            predicted_class_idx = np.argmax(pred)
            confidence = float(pred[predicted_class_idx])
            predicted_class = self.class_names[predicted_class_idx]
            results.append((predicted_class, confidence))
        
        return results
    
    def save_model(self, model_path: str):
        """
        Save the trained model.
        
        Args:
            model_path: Path to save the model
        """
        if self.model is None:
            raise ValueError("No model to save!")
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        # Save the model
        self.model.save(model_path)
        
        # Save model metadata
        metadata = {
            'model_type': self.model_type,
            'num_classes': self.num_classes,
            'img_size': self.img_size,
            'class_names': self.class_names,
            'pretrained': self.pretrained,
            'training_date': datetime.now().isoformat()
        }
        
        metadata_path = model_path.replace('.h5', '_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Model saved to {model_path}")
    
    def load_model(self, model_path: str):
        """
        Load a trained model.
        
        Args:
            model_path: Path to the saved model
        """
        # Load the model
        self.model = keras.models.load_model(model_path)
        
        # Load metadata
        metadata_path = model_path.replace('.h5', '_metadata.json')
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            
            self.model_type = metadata.get('model_type', 'custom')
            self.num_classes = metadata.get('num_classes', 0)
            self.img_size = tuple(metadata.get('img_size', (224, 224)))
            self.class_names = metadata.get('class_names', [])
            self.pretrained = metadata.get('pretrained', False)
        
        logger.info(f"Model loaded from {model_path}")
    
    def get_model_summary(self) -> str:
        """
        Get model summary as string.
        
        Returns:
            Model summary string
        """
        if self.model is None:
            return "No model available"
        
        # Capture model summary
        from io import StringIO
        summary_io = StringIO()
        self.model.summary(print_fn=lambda x: summary_io.write(x + '\n'))
        summary = summary_io.getvalue()
        summary_io.close()
        
        return summary

def create_model(num_classes: int, img_size: Tuple[int, int] = (224, 224),
                model_type: str = 'custom', pretrained: bool = True) -> ImageClassifier:
    """
    Convenience function to create an image classifier.
    
    Args:
        num_classes: Number of classes
        img_size: Input image size
        model_type: Type of model architecture
        pretrained: Whether to use pretrained weights
        
    Returns:
        ImageClassifier instance
    """
    return ImageClassifier(num_classes, img_size, model_type, pretrained)

if __name__ == "__main__":
    # Example usage
    print("Image Classifier Model Module")
    print("This module provides CNN architectures for image classification.")
    print("Use create_model() to instantiate a classifier.")