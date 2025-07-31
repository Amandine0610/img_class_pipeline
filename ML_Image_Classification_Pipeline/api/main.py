from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn
import os
import sys
import shutil
import json
import asyncio
from datetime import datetime
from typing import List, Dict, Optional
import logging
import numpy as np
from PIL import Image
import io
import base64
import zipfile
import tempfile

# Add src directory to path
sys.path.append('../src')

from prediction import create_prediction_service, ModelMonitor
from preprocessing import ImagePreprocessor
from model import ImageClassificationModel

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="ML Image Classification Pipeline API",
    description="Complete ML pipeline for image classification with monitoring and retraining",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
prediction_service = None
model_monitor = None
retraining_status = {"status": "idle", "progress": 0, "message": ""}

# Mount static files
if os.path.exists("../ui/static"):
    app.mount("/static", StaticFiles(directory="../ui/static"), name="static")

@app.on_event("startup")
async def startup_event():
    """Initialize services on startup."""
    global prediction_service, model_monitor
    
    try:
        logger.info("Initializing ML services...")
        
        # Initialize prediction service
        prediction_service = create_prediction_service(
            model_path="../models/best_model.h5",
            config_path="../models/model_config.json",
            preprocessing_config_path="../models/preprocessing_config.json"
        )
        
        # Initialize model monitor
        model_monitor = ModelMonitor(
            prediction_service=prediction_service,
            confidence_threshold=0.8,
            low_confidence_limit=50
        )
        
        logger.info("ML services initialized successfully!")
        
    except Exception as e:
        logger.error(f"Failed to initialize ML services: {e}")
        # Continue without services for development

@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main dashboard."""
    try:
        with open("../ui/dashboard.html", "r") as f:
            return HTMLResponse(content=f.read())
    except FileNotFoundError:
        return HTMLResponse("""
        <html>
            <head><title>ML Pipeline API</title></head>
            <body>
                <h1>ML Image Classification Pipeline API</h1>
                <p>API is running! Visit <a href="/docs">/docs</a> for API documentation.</p>
                <h2>Available Endpoints:</h2>
                <ul>
                    <li><a href="/health">/health</a> - Health check</li>
                    <li><a href="/predict">/predict</a> - Single image prediction</li>
                    <li><a href="/batch-predict">/batch-predict</a> - Batch predictions</li>
                    <li><a href="/stats">/stats</a> - Model statistics</li>
                    <li><a href="/monitoring">/monitoring</a> - Monitoring data</li>
                    <li><a href="/retrain">/retrain</a> - Trigger retraining</li>
                </ul>
            </body>
        </html>
        """)

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    if prediction_service:
        health_status = prediction_service.health_check()
        return health_status
    else:
        return {
            "status": "unhealthy",
            "message": "Prediction service not initialized",
            "timestamp": datetime.now().isoformat()
        }

@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    """
    Predict class for a single uploaded image.
    
    Args:
        file: Uploaded image file
        
    Returns:
        Prediction results with confidence scores
    """
    if not prediction_service:
        raise HTTPException(status_code=503, detail="Prediction service not available")
    
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Read and process image
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data))
        image_array = np.array(image.convert('RGB'))
        
        # Make prediction
        result = prediction_service.predict_from_array(image_array, return_probabilities=True)
        
        # Log prediction for monitoring
        if model_monitor:
            model_monitor.log_prediction(result)
        
        # Add metadata
        result.update({
            "filename": file.filename,
            "file_size": len(image_data),
            "image_dimensions": image_array.shape
        })
        
        return result
        
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/predict-base64")
async def predict_base64(data: dict):
    """
    Predict class for a base64 encoded image.
    
    Args:
        data: Dictionary with 'image' key containing base64 string
        
    Returns:
        Prediction results with confidence scores
    """
    if not prediction_service:
        raise HTTPException(status_code=503, detail="Prediction service not available")
    
    if 'image' not in data:
        raise HTTPException(status_code=400, detail="Missing 'image' field in request")
    
    try:
        # Make prediction
        result = prediction_service.predict_from_base64(data['image'], return_probabilities=True)
        
        # Log prediction for monitoring
        if model_monitor:
            model_monitor.log_prediction(result)
        
        return result
        
    except Exception as e:
        logger.error(f"Base64 prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/batch-predict")
async def batch_predict(files: List[UploadFile] = File(...)):
    """
    Predict classes for multiple uploaded images.
    
    Args:
        files: List of uploaded image files
        
    Returns:
        List of prediction results
    """
    if not prediction_service:
        raise HTTPException(status_code=503, detail="Prediction service not available")
    
    if len(files) > 50:  # Limit batch size
        raise HTTPException(status_code=400, detail="Batch size limited to 50 images")
    
    results = []
    
    for file in files:
        if not file.content_type.startswith("image/"):
            results.append({
                "filename": file.filename,
                "error": "File must be an image",
                "predicted_class": None,
                "confidence": 0.0
            })
            continue
        
        try:
            # Read and process image
            image_data = await file.read()
            image = Image.open(io.BytesIO(image_data))
            image_array = np.array(image.convert('RGB'))
            
            # Make prediction
            result = prediction_service.predict_from_array(image_array)
            
            # Log prediction for monitoring
            if model_monitor:
                model_monitor.log_prediction(result)
            
            # Add metadata
            result.update({
                "filename": file.filename,
                "file_size": len(image_data)
            })
            
            results.append(result)
            
        except Exception as e:
            logger.error(f"Batch prediction failed for {file.filename}: {e}")
            results.append({
                "filename": file.filename,
                "error": str(e),
                "predicted_class": None,
                "confidence": 0.0
            })
    
    return {"results": results, "total_processed": len(results)}

@app.get("/stats")
async def get_model_stats():
    """Get model performance statistics."""
    if not prediction_service:
        raise HTTPException(status_code=503, detail="Prediction service not available")
    
    stats = prediction_service.get_performance_stats()
    
    # Add monitoring stats if available
    if model_monitor:
        monitoring_stats = model_monitor.get_monitoring_stats()
        stats.update({"monitoring": monitoring_stats})
    
    return stats

@app.get("/monitoring")
async def get_monitoring_data():
    """Get detailed monitoring data."""
    if not model_monitor:
        raise HTTPException(status_code=503, detail="Model monitor not available")
    
    return model_monitor.get_monitoring_stats()

@app.post("/upload-training-data")
async def upload_training_data(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    class_name: str = Form(...)
):
    """
    Upload new training data for a specific class.
    
    Args:
        file: ZIP file containing images or single image
        class_name: Name of the class for the images
        
    Returns:
        Upload confirmation
    """
    if not file.filename.lower().endswith(('.zip', '.png', '.jpg', '.jpeg')):
        raise HTTPException(
            status_code=400, 
            detail="File must be a ZIP archive or image file"
        )
    
    try:
        # Create upload directory
        upload_dir = f"../data/new_training/{class_name}"
        os.makedirs(upload_dir, exist_ok=True)
        
        # Save uploaded file
        file_content = await file.read()
        
        if file.filename.lower().endswith('.zip'):
            # Handle ZIP file
            with tempfile.NamedTemporaryFile(delete=False, suffix='.zip') as temp_file:
                temp_file.write(file_content)
                temp_file_path = temp_file.name
            
            # Extract ZIP
            with zipfile.ZipFile(temp_file_path, 'r') as zip_ref:
                zip_ref.extractall(upload_dir)
            
            os.unlink(temp_file_path)
            
        else:
            # Handle single image
            image_path = os.path.join(upload_dir, file.filename)
            with open(image_path, 'wb') as f:
                f.write(file_content)
        
        # Count uploaded files
        uploaded_count = len([f for f in os.listdir(upload_dir) 
                            if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        
        return {
            "message": "Training data uploaded successfully",
            "class_name": class_name,
            "files_uploaded": uploaded_count,
            "upload_path": upload_dir
        }
        
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")

@app.post("/retrain")
async def trigger_retraining(background_tasks: BackgroundTasks):
    """
    Trigger model retraining with new data.
    
    Returns:
        Retraining status
    """
    global retraining_status
    
    if retraining_status["status"] == "running":
        return {"message": "Retraining already in progress", "status": retraining_status}
    
    # Start retraining in background
    background_tasks.add_task(perform_retraining)
    
    retraining_status = {
        "status": "running",
        "progress": 0,
        "message": "Retraining started",
        "start_time": datetime.now().isoformat()
    }
    
    return {"message": "Retraining started", "status": retraining_status}

@app.get("/retrain-status")
async def get_retrain_status():
    """Get current retraining status."""
    return {"status": retraining_status}

async def perform_retraining():
    """Perform model retraining in the background."""
    global retraining_status, prediction_service
    
    try:
        retraining_status.update({
            "status": "running",
            "progress": 10,
            "message": "Loading new training data..."
        })
        
        # Check if new training data exists
        new_data_dir = "../data/new_training"
        if not os.path.exists(new_data_dir) or not os.listdir(new_data_dir):
            retraining_status.update({
                "status": "failed",
                "progress": 0,
                "message": "No new training data found"
            })
            return
        
        retraining_status.update({
            "progress": 30,
            "message": "Preparing datasets..."
        })
        
        # Initialize preprocessor and load data
        preprocessor = ImagePreprocessor(img_size=(224, 224), normalize=True, augment=True)
        
        # For demo purposes, use existing data
        # In production, you would load the new uploaded data
        import tensorflow as tf
        (x_train, y_train), _ = tf.keras.datasets.cifar10.load_data()
        
        # Use a small subset for quick retraining
        subset_size = 500
        x_subset = x_train[:subset_size]
        y_subset = tf.keras.utils.to_categorical(y_train[:subset_size], 10)
        
        # Resize images
        x_subset_resized = []
        for img in x_subset:
            img_resized = tf.image.resize(img, [224, 224])
            x_subset_resized.append(img_resized.numpy() / 255.0)
        x_subset_resized = np.array(x_subset_resized)
        
        retraining_status.update({
            "progress": 50,
            "message": "Creating datasets..."
        })
        
        # Create datasets
        train_dataset = tf.data.Dataset.from_tensor_slices((x_subset_resized, y_subset)).batch(16)
        val_dataset = train_dataset.take(10)  # Small validation set
        
        retraining_status.update({
            "progress": 70,
            "message": "Retraining model..."
        })
        
        # Load current model
        model = ImageClassificationModel(num_classes=10, img_size=(224, 224))
        model.load_model("../models/best_model.h5", "../models/model_config.json")
        
        # Retrain model
        model.retrain_model(
            new_train_dataset=train_dataset,
            new_val_dataset=val_dataset,
            epochs=3,
            learning_rate=0.0001
        )
        
        retraining_status.update({
            "progress": 90,
            "message": "Saving retrained model..."
        })
        
        # Save retrained model
        model.save_model("../models/retrained_model.h5", "../models/retrained_model_config.json")
        
        # Reload prediction service with new model
        prediction_service = create_prediction_service(
            model_path="../models/retrained_model.h5",
            config_path="../models/retrained_model_config.json",
            preprocessing_config_path="../models/preprocessing_config.json"
        )
        
        retraining_status.update({
            "status": "completed",
            "progress": 100,
            "message": "Retraining completed successfully",
            "completion_time": datetime.now().isoformat()
        })
        
        logger.info("Model retraining completed successfully")
        
    except Exception as e:
        logger.error(f"Retraining failed: {e}")
        retraining_status.update({
            "status": "failed",
            "progress": 0,
            "message": f"Retraining failed: {str(e)}",
            "error_time": datetime.now().isoformat()
        })

@app.get("/model-info")
async def get_model_info():
    """Get detailed model information."""
    if not prediction_service:
        raise HTTPException(status_code=503, detail="Prediction service not available")
    
    health_status = prediction_service.health_check()
    stats = prediction_service.get_performance_stats()
    
    return {
        "model_info": health_status,
        "performance_stats": stats,
        "retraining_status": retraining_status
    }

@app.post("/reset-monitoring")
async def reset_monitoring():
    """Reset monitoring statistics."""
    if not model_monitor:
        raise HTTPException(status_code=503, detail="Model monitor not available")
    
    model_monitor.reset_monitoring()
    
    if prediction_service:
        prediction_service.reset_stats()
    
    return {"message": "Monitoring statistics reset successfully"}

@app.get("/export-model")
async def export_model():
    """Export current model configuration."""
    if not prediction_service:
        raise HTTPException(status_code=503, detail="Prediction service not available")
    
    try:
        # Get model configuration
        with open("../models/model_config.json", "r") as f:
            model_config = json.load(f)
        
        with open("../models/preprocessing_config.json", "r") as f:
            preprocessing_config = json.load(f)
        
        export_data = {
            "model_config": model_config,
            "preprocessing_config": preprocessing_config,
            "export_timestamp": datetime.now().isoformat(),
            "model_stats": prediction_service.get_performance_stats()
        }
        
        return export_data
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Export failed: {str(e)}")

# Error handlers
@app.exception_handler(404)
async def not_found_handler(request, exc):
    return JSONResponse(
        status_code=404,
        content={"message": "Endpoint not found", "path": str(request.url)}
    )

@app.exception_handler(500)
async def internal_error_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={"message": "Internal server error", "detail": str(exc)}
    )

if __name__ == "__main__":
    # Create necessary directories
    os.makedirs("../models", exist_ok=True)
    os.makedirs("../data/new_training", exist_ok=True)
    
    # Run the application
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )