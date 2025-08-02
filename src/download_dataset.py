import os
import requests
import zipfile
import shutil
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def download_file(url: str, filename: str):
    """Download a file from URL."""
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        with open(filename, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        
        logger.info(f"Downloaded {filename}")
        return True
    except Exception as e:
        logger.error(f"Error downloading {filename}: {e}")
        return False

def extract_zip(zip_path: str, extract_path: str):
    """Extract ZIP file."""
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_path)
        logger.info(f"Extracted {zip_path} to {extract_path}")
        return True
    except Exception as e:
        logger.error(f"Error extracting {zip_path}: {e}")
        return False

def create_sample_dataset():
    """Create a sample dataset structure for demonstration."""
    data_path = Path("data")
    train_path = data_path / "train"
    test_path = data_path / "test"
    
    # Create directories
    train_path.mkdir(parents=True, exist_ok=True)
    test_path.mkdir(parents=True, exist_ok=True)
    
    # Create sample class directories
    classes = ["cat", "dog", "bird"]
    
    for class_name in classes:
        (train_path / class_name).mkdir(exist_ok=True)
        (test_path / class_name).mkdir(exist_ok=True)
    
    logger.info("Created sample dataset structure")
    logger.info("Please add your own images to the data/train and data/test directories")
    logger.info("Organize images by class in subdirectories")

def download_cifar10_sample():
    """Download a small sample of CIFAR-10 dataset."""
    try:
        import tensorflow as tf
        from tensorflow.keras.datasets import cifar10
        
        logger.info("Downloading CIFAR-10 sample...")
        
        # Load CIFAR-10
        (x_train, y_train), (x_test, y_test) = cifar10.load_data()
        
        # CIFAR-10 class names
        class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                      'dog', 'frog', 'horse', 'ship', 'truck']
        
        # Create directories
        data_path = Path("data")
        train_path = data_path / "train"
        test_path = data_path / "test"
        
        train_path.mkdir(parents=True, exist_ok=True)
        test_path.mkdir(parents=True, exist_ok=True)
        
        # Create class directories
        for class_name in class_names:
            (train_path / class_name).mkdir(exist_ok=True)
            (test_path / class_name).mkdir(exist_ok=True)
        
        # Save sample images (first 100 from each class)
        for class_idx in range(10):
            class_name = class_names[class_idx]
            
            # Training images
            class_indices = (y_train.flatten() == class_idx)
            class_images = x_train[class_indices][:100]  # First 100 images
            
            for i, img in enumerate(class_images):
                img_path = train_path / class_name / f"train_{class_idx}_{i}.jpg"
                tf.keras.preprocessing.image.save_img(img_path, img)
            
            # Test images
            class_indices = (y_test.flatten() == class_idx)
            class_images = x_test[class_indices][:20]  # First 20 images
            
            for i, img in enumerate(class_images):
                img_path = test_path / class_name / f"test_{class_idx}_{i}.jpg"
                tf.keras.preprocessing.image.save_img(img_path, img)
        
        logger.info("CIFAR-10 sample dataset created successfully!")
        logger.info(f"Training images: {len(x_train)}")
        logger.info(f"Test images: {len(x_test)}")
        
    except ImportError:
        logger.error("TensorFlow not available. Creating empty dataset structure.")
        create_sample_dataset()
    except Exception as e:
        logger.error(f"Error creating CIFAR-10 sample: {e}")
        create_sample_dataset()

def download_custom_dataset():
    """Download a custom dataset (if available)."""
    # This is a placeholder for downloading a custom dataset
    # You can modify this to download your preferred dataset
    
    dataset_url = "https://example.com/dataset.zip"  # Replace with actual URL
    dataset_file = "dataset.zip"
    
    logger.info("Attempting to download custom dataset...")
    
    if download_file(dataset_url, dataset_file):
        if extract_zip(dataset_file, "data"):
            os.remove(dataset_file)
            logger.info("Custom dataset downloaded and extracted successfully!")
        else:
            logger.error("Failed to extract custom dataset")
    else:
        logger.warning("Could not download custom dataset. Creating sample structure.")
        create_sample_dataset()

def main():
    """Main function to download and prepare dataset."""
    logger.info("Starting dataset preparation...")
    
    # Check if data directory already exists
    if os.path.exists("data/train") and os.path.exists("data/test"):
        logger.info("Dataset already exists. Skipping download.")
        return
    
    # Try to download CIFAR-10 sample
    download_cifar10_sample()
    
    logger.info("Dataset preparation completed!")
    logger.info("You can now run the training script.")

if __name__ == "__main__":
    main()