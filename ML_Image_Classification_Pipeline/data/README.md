# Data Directory

This directory contains all datasets used for training, testing, and retraining the image classification model.

## Directory Structure

```
data/
├── train/              # Training dataset
│   ├── class1/         # Images for class 1
│   ├── class2/         # Images for class 2
│   └── ...
├── test/               # Test dataset
│   ├── class1/         # Test images for class 1
│   ├── class2/         # Test images for class 2
│   └── ...
└── new_training/       # New training data uploaded via API
    ├── class1/         # New images for class 1
    ├── class2/         # New images for class 2
    └── ...
```

## Sample Data

The project includes automatic download of the CIFAR-10 dataset for demonstration purposes:

- **Classes**: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck
- **Training Images**: 1,000 images (100 per class)
- **Test Images**: 200 images (20 per class)
- **Image Size**: 32x32 pixels (resized to 224x224 for training)

## Adding Your Own Data

### Option 1: Manual Upload
1. Create directories for each class in `train/` and `test/`
2. Place images in the appropriate class directories
3. Supported formats: PNG, JPG, JPEG, BMP, TIFF

### Option 2: Via API
1. Use the `/upload-training-data` endpoint
2. Upload ZIP archives or individual images
3. Specify the class name in the request

### Option 3: Via Web Dashboard
1. Open the dashboard at http://localhost:8000
2. Use the "Upload Training Data" section
3. Select class name and upload files

## Data Requirements

- **Image Formats**: PNG, JPG, JPEG, BMP, TIFF
- **Minimum Size**: 32x32 pixels (images will be resized to 224x224)
- **Color Channels**: RGB (grayscale images will be converted)
- **File Size**: Recommended < 10MB per image

## Data Preprocessing

All images undergo the following preprocessing:
1. **Resizing**: Scaled to 224x224 pixels
2. **Normalization**: Pixel values scaled to [0, 1] range
3. **Color Conversion**: Converted to RGB if needed
4. **Data Augmentation**: Random flips, rotations, brightness/contrast changes (training only)

## Data Privacy and Security

- All uploaded data is stored locally in this directory
- No data is transmitted to external services
- Consider data privacy regulations when using real-world datasets
- Use appropriate access controls for sensitive data

## Cleaning Up Data

To remove all data and start fresh:

```bash
# Remove all training data
rm -rf train/*

# Remove all test data
rm -rf test/*

# Remove uploaded training data
rm -rf new_training/*

# Re-download sample data
python -c "from src.preprocessing import download_sample_dataset; download_sample_dataset()"
```

## Data Statistics

After loading data, you can view statistics in:
- Jupyter notebook: `notebook/ML_Image_Classification_Pipeline.ipynb`
- Web dashboard: http://localhost:8000
- API endpoint: `/stats`

## Troubleshooting

**Issue**: Images not loading
- Check file permissions
- Verify supported image formats
- Ensure directory structure is correct

**Issue**: Out of memory during training
- Reduce batch size in model configuration
- Use smaller images or fewer training samples
- Enable data generators for large datasets

**Issue**: Poor model performance
- Ensure balanced classes (similar number of images per class)
- Check image quality and relevance
- Consider data augmentation settings