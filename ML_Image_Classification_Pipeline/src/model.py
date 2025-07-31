import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.applications import MobileNetV2, ResNet50, VGG16
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import json
import logging
from datetime import datetime
from typing import Tuple, Dict, List, Optional
import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ImageClassificationModel:
    """
    A comprehensive image classification model class with training, evaluation, and retraining capabilities.
    """
    
    def __init__(self, num_classes: int, img_size: Tuple[int, int] = (224, 224),
                 model_type: str = 'custom_cnn', pretrained: bool = True):
        """
        Initialize the model.
        
        Args:
            num_classes: Number of classes for classification
            img_size: Input image size (height, width)
            model_type: Type of model ('custom_cnn', 'mobilenet', 'resnet50', 'vgg16')
            pretrained: Whether to use pretrained weights (for transfer learning models)
        """
        self.num_classes = num_classes
        self.img_size = img_size
        self.model_type = model_type
        self.pretrained = pretrained
        self.model = None
        self.history = None
        self.training_metrics = {}
        
    def build_model(self) -> tf.keras.Model:
        """
        Build the neural network model based on the specified type.
        
        Returns:
            Compiled Keras model
        """
        logger.info(f"Building {self.model_type} model...")
        
        if self.model_type == 'custom_cnn':
            self.model = self._build_custom_cnn()
        elif self.model_type == 'mobilenet':
            self.model = self._build_mobilenet()
        elif self.model_type == 'resnet50':
            self.model = self._build_resnet50()
        elif self.model_type == 'vgg16':
            self.model = self._build_vgg16()
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")
        
        # Compile the model
        self.model.compile(
            optimizer=optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_k_categorical_accuracy']
        )
        
        logger.info(f"Model built successfully. Total parameters: {self.model.count_params():,}")
        return self.model
    
    def _build_custom_cnn(self) -> tf.keras.Model:
        """Build a custom CNN architecture."""
        model = models.Sequential([
            # First Convolutional Block
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=(*self.img_size, 3)),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Second Convolutional Block
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Third Convolutional Block
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Fourth Convolutional Block
            layers.Conv2D(256, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.Conv2D(256, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Classifier
            layers.GlobalAveragePooling2D(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        return model
    
    def _build_mobilenet(self) -> tf.keras.Model:
        """Build MobileNetV2-based model."""
        base_model = MobileNetV2(
            input_shape=(*self.img_size, 3),
            include_top=False,
            weights='imagenet' if self.pretrained else None
        )
        
        # Freeze base model layers for transfer learning
        base_model.trainable = False
        
        model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        return model
    
    def _build_resnet50(self) -> tf.keras.Model:
        """Build ResNet50-based model."""
        base_model = ResNet50(
            input_shape=(*self.img_size, 3),
            include_top=False,
            weights='imagenet' if self.pretrained else None
        )
        
        # Freeze base model layers for transfer learning
        base_model.trainable = False
        
        model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(1024, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(512, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        return model
    
    def _build_vgg16(self) -> tf.keras.Model:
        """Build VGG16-based model."""
        base_model = VGG16(
            input_shape=(*self.img_size, 3),
            include_top=False,
            weights='imagenet' if self.pretrained else None
        )
        
        # Freeze base model layers for transfer learning
        base_model.trainable = False
        
        model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(1024, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(512, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        return model
    
    def train_model(self, train_dataset: tf.data.Dataset, val_dataset: tf.data.Dataset,
                   epochs: int = 50, patience: int = 10, save_path: str = 'models/best_model.h5') -> Dict:
        """
        Train the model with early stopping and model checkpointing.
        
        Args:
            train_dataset: Training dataset
            val_dataset: Validation dataset
            epochs: Maximum number of epochs
            patience: Early stopping patience
            save_path: Path to save the best model
            
        Returns:
            Training history dictionary
        """
        logger.info(f"Starting training for {epochs} epochs...")
        
        # Create callbacks
        callbacks_list = [
            callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=patience,
                restore_best_weights=True,
                verbose=1
            ),
            callbacks.ModelCheckpoint(
                save_path,
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        # Train the model
        self.history = self.model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=epochs,
            callbacks=callbacks_list,
            verbose=1
        )
        
        # Store training metrics
        self.training_metrics = {
            'final_train_accuracy': self.history.history['accuracy'][-1],
            'final_val_accuracy': self.history.history['val_accuracy'][-1],
            'final_train_loss': self.history.history['loss'][-1],
            'final_val_loss': self.history.history['val_loss'][-1],
            'best_val_accuracy': max(self.history.history['val_accuracy']),
            'epochs_trained': len(self.history.history['accuracy']),
            'training_time': datetime.now().isoformat()
        }
        
        logger.info(f"Training completed. Best validation accuracy: {self.training_metrics['best_val_accuracy']:.4f}")
        
        return self.history.history
    
    def evaluate_model(self, test_dataset: tf.data.Dataset, class_names: List[str]) -> Dict:
        """
        Comprehensive model evaluation with multiple metrics.
        
        Args:
            test_dataset: Test dataset
            class_names: List of class names
            
        Returns:
            Dictionary containing evaluation metrics
        """
        logger.info("Evaluating model...")
        
        # Get predictions
        y_true = []
        y_pred = []
        y_pred_proba = []
        
        for batch_x, batch_y in test_dataset:
            predictions = self.model.predict(batch_x, verbose=0)
            y_pred_proba.extend(predictions)
            y_pred.extend(np.argmax(predictions, axis=1))
            y_true.extend(np.argmax(batch_y, axis=1))
        
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        y_pred_proba = np.array(y_pred_proba)
        
        # Calculate metrics
        accuracy = accuracy_score(y_true, y_pred)
        
        # Classification report
        class_report = classification_report(
            y_true, y_pred, target_names=class_names, output_dict=True
        )
        
        # Confusion matrix
        conf_matrix = confusion_matrix(y_true, y_pred)
        
        evaluation_results = {
            'accuracy': accuracy,
            'classification_report': class_report,
            'confusion_matrix': conf_matrix.tolist(),
            'y_true': y_true.tolist(),
            'y_pred': y_pred.tolist(),
            'y_pred_proba': y_pred_proba.tolist(),
            'class_names': class_names,
            'evaluation_time': datetime.now().isoformat()
        }
        
        logger.info(f"Evaluation completed. Test accuracy: {accuracy:.4f}")
        
        return evaluation_results
    
    def predict_single(self, image: np.ndarray, class_names: List[str]) -> Dict:
        """
        Make prediction on a single image.
        
        Args:
            image: Preprocessed image array
            class_names: List of class names
            
        Returns:
            Prediction results dictionary
        """
        if self.model is None:
            raise ValueError("Model not loaded. Please load or train a model first.")
        
        # Make prediction
        prediction = self.model.predict(image, verbose=0)
        predicted_class_idx = np.argmax(prediction[0])
        confidence = float(prediction[0][predicted_class_idx])
        
        # Get top 3 predictions
        top_3_idx = np.argsort(prediction[0])[-3:][::-1]
        top_3_predictions = [
            {
                'class': class_names[idx],
                'confidence': float(prediction[0][idx])
            }
            for idx in top_3_idx
        ]
        
        return {
            'predicted_class': class_names[predicted_class_idx],
            'confidence': confidence,
            'top_3_predictions': top_3_predictions,
            'prediction_time': datetime.now().isoformat()
        }
    
    def retrain_model(self, new_train_dataset: tf.data.Dataset, new_val_dataset: tf.data.Dataset,
                     epochs: int = 10, learning_rate: float = 0.0001) -> Dict:
        """
        Retrain the model with new data using fine-tuning.
        
        Args:
            new_train_dataset: New training dataset
            new_val_dataset: New validation dataset
            epochs: Number of epochs for retraining
            learning_rate: Learning rate for fine-tuning
            
        Returns:
            Retraining history dictionary
        """
        logger.info("Starting model retraining...")
        
        if self.model is None:
            raise ValueError("No model to retrain. Please load or train a model first.")
        
        # Unfreeze some layers for fine-tuning (if using transfer learning)
        if self.model_type in ['mobilenet', 'resnet50', 'vgg16']:
            # Unfreeze the last few layers of the base model
            base_model = self.model.layers[0]
            base_model.trainable = True
            
            # Fine-tune from this layer onwards
            fine_tune_at = len(base_model.layers) - 20
            
            # Freeze all the layers before fine_tune_at
            for layer in base_model.layers[:fine_tune_at]:
                layer.trainable = False
        
        # Recompile with lower learning rate
        self.model.compile(
            optimizer=optimizers.Adam(learning_rate=learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_k_categorical_accuracy']
        )
        
        # Retrain the model
        retrain_history = self.model.fit(
            new_train_dataset,
            validation_data=new_val_dataset,
            epochs=epochs,
            verbose=1
        )
        
        # Update training metrics
        self.training_metrics.update({
            'retrain_final_accuracy': retrain_history.history['accuracy'][-1],
            'retrain_final_val_accuracy': retrain_history.history['val_accuracy'][-1],
            'retrain_epochs': epochs,
            'retrain_time': datetime.now().isoformat()
        })
        
        logger.info("Model retraining completed.")
        
        return retrain_history.history
    
    def save_model(self, model_path: str, config_path: str):
        """
        Save the model and its configuration.
        
        Args:
            model_path: Path to save the model
            config_path: Path to save the configuration
        """
        if self.model is None:
            raise ValueError("No model to save.")
        
        # Save model
        self.model.save(model_path)
        
        # Save configuration
        config = {
            'num_classes': self.num_classes,
            'img_size': self.img_size,
            'model_type': self.model_type,
            'pretrained': self.pretrained,
            'training_metrics': self.training_metrics
        }
        
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        logger.info(f"Model saved to {model_path}")
        logger.info(f"Configuration saved to {config_path}")
    
    def load_model(self, model_path: str, config_path: str):
        """
        Load a saved model and its configuration.
        
        Args:
            model_path: Path to the saved model
            config_path: Path to the saved configuration
        """
        # Load configuration
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        self.num_classes = config['num_classes']
        self.img_size = tuple(config['img_size'])
        self.model_type = config['model_type']
        self.pretrained = config['pretrained']
        self.training_metrics = config.get('training_metrics', {})
        
        # Load model
        self.model = tf.keras.models.load_model(model_path)
        
        logger.info(f"Model loaded from {model_path}")
        logger.info(f"Configuration loaded from {config_path}")
    
    def plot_training_history(self, save_path: str = None):
        """
        Plot training history.
        
        Args:
            save_path: Path to save the plot (optional)
        """
        if self.history is None:
            logger.warning("No training history available.")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot training & validation accuracy
        axes[0, 0].plot(self.history.history['accuracy'], label='Training Accuracy')
        axes[0, 0].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Plot training & validation loss
        axes[0, 1].plot(self.history.history['loss'], label='Training Loss')
        axes[0, 1].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Plot top-k accuracy if available
        if 'top_k_categorical_accuracy' in self.history.history:
            axes[1, 0].plot(self.history.history['top_k_categorical_accuracy'], 
                           label='Training Top-K Accuracy')
            axes[1, 0].plot(self.history.history['val_top_k_categorical_accuracy'], 
                           label='Validation Top-K Accuracy')
            axes[1, 0].set_title('Top-K Categorical Accuracy')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Top-K Accuracy')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        
        # Plot learning rate if available
        if hasattr(self, 'lr_history'):
            axes[1, 1].plot(self.lr_history)
            axes[1, 1].set_title('Learning Rate')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Learning Rate')
            axes[1, 1].grid(True)
        else:
            axes[1, 1].text(0.5, 0.5, 'Learning Rate History\nNot Available', 
                           ha='center', va='center', transform=axes[1, 1].transAxes)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Training history plot saved to {save_path}")
        
        plt.show()
    
    def plot_confusion_matrix(self, evaluation_results: Dict, save_path: str = None):
        """
        Plot confusion matrix.
        
        Args:
            evaluation_results: Results from evaluate_model
            save_path: Path to save the plot (optional)
        """
        conf_matrix = np.array(evaluation_results['confusion_matrix'])
        class_names = evaluation_results['class_names']
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix plot saved to {save_path}")
        
        plt.show()
    
    def get_model_summary(self) -> str:
        """
        Get model architecture summary.
        
        Returns:
            Model summary as string
        """
        if self.model is None:
            return "No model available."
        
        summary_list = []
        self.model.summary(print_fn=lambda x: summary_list.append(x))
        return '\n'.join(summary_list)

if __name__ == "__main__":
    # Example usage
    logger.info("Image Classification Model - Example Usage")
    
    # Initialize model
    model = ImageClassificationModel(
        num_classes=10,
        img_size=(224, 224),
        model_type='custom_cnn',
        pretrained=False
    )
    
    # Build model
    model.build_model()
    
    # Print model summary
    print("\nModel Summary:")
    print(model.get_model_summary())