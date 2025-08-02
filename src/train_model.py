import os
import sys
import json
import logging
from datetime import datetime
from pathlib import Path

# Add src directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from preprocessing import ImagePreprocessor, load_and_preprocess_dataset
from model import ImageClassifier, create_model

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def train_model(data_path: str = "data/train", 
                model_path: str = "models/image_classifier.h5",
                img_size: tuple = (224, 224),
                model_type: str = "custom",
                epochs: int = 50,
                batch_size: int = 32):
    """
    Train the image classification model.
    
    Args:
        data_path: Path to training data
        model_path: Path to save the trained model
        img_size: Input image size
        model_type: Type of model architecture
        epochs: Number of training epochs
        batch_size: Batch size for training
    """
    
    logger.info("Starting model training...")
    logger.info(f"Data path: {data_path}")
    logger.info(f"Model path: {model_path}")
    logger.info(f"Image size: {img_size}")
    logger.info(f"Model type: {model_type}")
    logger.info(f"Epochs: {epochs}")
    
    # Check if data exists
    if not os.path.exists(data_path):
        logger.error(f"Data path {data_path} does not exist!")
        logger.info("Please run: python src/download_dataset.py")
        return False
    
    try:
        # Load and preprocess data
        logger.info("Loading and preprocessing data...")
        images, labels, preprocessor = load_and_preprocess_dataset(data_path, img_size)
        
        # Create data generators
        logger.info("Creating data generators...")
        train_generator, val_generator = preprocessor.create_data_generators(images, labels)
        
        # Create model
        logger.info("Creating model...")
        classifier = create_model(
            num_classes=len(preprocessor.class_names),
            img_size=img_size,
            model_type=model_type,
            pretrained=True
        )
        
        # Set class names
        classifier.class_names = preprocessor.class_names
        
        # Train the model
        logger.info("Training model...")
        history = classifier.train(
            train_generator=train_generator,
            val_generator=val_generator,
            epochs=epochs,
            batch_size=batch_size
        )
        
        # Save the model
        logger.info("Saving model...")
        classifier.save_model(model_path)
        
        # Plot training history
        logger.info("Generating training plots...")
        classifier.plot_training_history("models/training_history.png")
        
        # Save preprocessing info
        dataset_info = preprocessor.get_dataset_info(images, labels)
        preprocessor.save_preprocessing_info(dataset_info, "models/preprocessing_info.json")
        
        logger.info("Training completed successfully!")
        logger.info(f"Model saved to: {model_path}")
        logger.info(f"Training history saved to: models/training_history.png")
        logger.info(f"Preprocessing info saved to: models/preprocessing_info.json")
        
        return True
        
    except Exception as e:
        logger.error(f"Error during training: {e}")
        return False

def evaluate_model(model_path: str = "models/image_classifier.h5",
                  test_path: str = "data/test"):
    """
    Evaluate the trained model on test data.
    
    Args:
        model_path: Path to the trained model
        test_path: Path to test data
    """
    
    logger.info("Starting model evaluation...")
    
    try:
        # Load the model
        classifier = ImageClassifier(num_classes=0)  # Will be loaded from file
        classifier.load_model(model_path)
        
        # Load test data
        preprocessor = ImagePreprocessor(classifier.img_size)
        test_images, test_labels = preprocessor.load_dataset(test_path)
        test_images = preprocessor.preprocess_images(test_images)
        
        # Create test generator
        test_generator, _ = preprocessor.create_data_generators(test_images, test_labels)
        
        # Evaluate the model
        logger.info("Evaluating model...")
        results = classifier.evaluate(test_generator)
        
        # Print results
        logger.info("Evaluation Results:")
        logger.info(f"Test Accuracy: {results['test_accuracy']:.4f}")
        logger.info(f"Test Top-3 Accuracy: {results['test_top3_accuracy']:.4f}")
        logger.info(f"Test Loss: {results['test_loss']:.4f}")
        
        # Plot confusion matrix
        logger.info("Generating confusion matrix...")
        classifier.plot_confusion_matrix(results['confusion_matrix'], "models/confusion_matrix.png")
        
        # Save evaluation results
        evaluation_results = {
            'test_accuracy': float(results['test_accuracy']),
            'test_top3_accuracy': float(results['test_top3_accuracy']),
            'test_loss': float(results['test_loss']),
            'classification_report': results['classification_report'],
            'evaluation_date': datetime.now().isoformat()
        }
        
        with open("models/evaluation_results.json", 'w') as f:
            json.dump(evaluation_results, f, indent=2)
        
        logger.info("Evaluation completed successfully!")
        logger.info(f"Confusion matrix saved to: models/confusion_matrix.png")
        logger.info(f"Evaluation results saved to: models/evaluation_results.json")
        
        return True
        
    except Exception as e:
        logger.error(f"Error during evaluation: {e}")
        return False

def main():
    """Main training function."""
    
    # Create models directory
    os.makedirs("models", exist_ok=True)
    
    # Training parameters
    training_params = {
        'data_path': "data/train",
        'model_path': "models/image_classifier.h5",
        'img_size': (224, 224),
        'model_type': "custom",  # Options: 'custom', 'vgg16', 'resnet50', 'mobilenet'
        'epochs': 30,  # Reduced for faster training
        'batch_size': 32
    }
    
    # Train the model
    logger.info("=" * 50)
    logger.info("IMAGE CLASSIFICATION MODEL TRAINING")
    logger.info("=" * 50)
    
    success = train_model(**training_params)
    
    if success:
        logger.info("=" * 50)
        logger.info("TRAINING COMPLETED SUCCESSFULLY")
        logger.info("=" * 50)
        
        # Evaluate the model
        logger.info("Starting model evaluation...")
        evaluate_model()
        
        logger.info("=" * 50)
        logger.info("ALL PROCESSES COMPLETED")
        logger.info("=" * 50)
        logger.info("You can now:")
        logger.info("1. Start the API server: python src/app.py")
        logger.info("2. Run the web interface: streamlit run src/streamlit_app.py")
        logger.info("3. Test predictions using the API or web interface")
        
    else:
        logger.error("Training failed!")
        logger.error("Please check the error messages above and try again.")

if __name__ == "__main__":
    main()