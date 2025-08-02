import streamlit as st
import requests
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import time
import os
from datetime import datetime
import base64
from PIL import Image
import io

# Configure page
st.set_page_config(
    page_title="Image Classification ML Pipeline",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API configuration
API_BASE_URL = "http://localhost:8000"

def check_api_health():
    """Check if the API is running."""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        return response.status_code == 200
    except:
        return False

def get_model_info():
    """Get model information from API."""
    try:
        response = requests.get(f"{API_BASE_URL}/model_info")
        if response.status_code == 200:
            return response.json()
        return None
    except:
        return None

def get_training_status():
    """Get current training status."""
    try:
        response = requests.get(f"{API_BASE_URL}/training_status")
        if response.status_code == 200:
            return response.json()
        return None
    except:
        return None

def get_metrics():
    """Get model performance metrics."""
    try:
        response = requests.get(f"{API_BASE_URL}/metrics")
        if response.status_code == 200:
            return response.json()
        return None
    except:
        return None

def predict_image(image_file):
    """Predict a single image."""
    try:
        files = {'image': image_file}
        response = requests.post(f"{API_BASE_URL}/predict", files=files)
        if response.status_code == 200:
            return response.json()
        return None
    except Exception as e:
        st.error(f"Error making prediction: {e}")
        return None

def trigger_retraining(data_file):
    """Trigger model retraining."""
    try:
        files = {'data': data_file}
        response = requests.post(f"{API_BASE_URL}/retrain", files=files)
        if response.status_code == 200:
            return response.json()
        return None
    except Exception as e:
        st.error(f"Error triggering retraining: {e}")
        return None

def create_metrics_dashboard(metrics):
    """Create metrics dashboard."""
    if not metrics:
        return
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Accuracy", f"{metrics['accuracy']:.1%}")
    
    with col2:
        st.metric("Precision", f"{metrics['precision']:.1%}")
    
    with col3:
        st.metric("Recall", f"{metrics['recall']:.1%}")
    
    with col4:
        st.metric("F1 Score", f"{metrics['f1_score']:.1%}")

def create_performance_chart(metrics):
    """Create performance metrics chart."""
    if not metrics:
        return
    
    fig = go.Figure()
    
    metrics_data = {
        'Accuracy': metrics['accuracy'],
        'Precision': metrics['precision'],
        'Recall': metrics['recall'],
        'F1 Score': metrics['f1_score']
    }
    
    fig.add_trace(go.Bar(
        x=list(metrics_data.keys()),
        y=list(metrics_data.values()),
        marker_color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    ))
    
    fig.update_layout(
        title="Model Performance Metrics",
        xaxis_title="Metric",
        yaxis_title="Score",
        yaxis=dict(range=[0, 1]),
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)

def create_training_progress_chart():
    """Create training progress chart."""
    status = get_training_status()
    if not status:
        return
    
    if status['status'] == 'training':
        progress = status['progress']
        message = status['message']
        
        st.progress(progress / 100)
        st.info(f"Training Progress: {progress}% - {message}")
        
        # Auto-refresh every 2 seconds during training
        time.sleep(2)
        st.experimental_rerun()
    
    elif status['status'] == 'completed':
        st.success("Training completed successfully!")
    
    elif status['status'] == 'error':
        st.error(f"Training failed: {status['message']}")

def main():
    st.title("🔍 Image Classification ML Pipeline")
    st.markdown("---")
    
    # Check API health
    if not check_api_health():
        st.error("⚠️ API server is not running. Please start the API server first.")
        st.info("Run: `python src/app.py`")
        return
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page",
        ["Dashboard", "Predictions", "Data Upload", "Model Retraining", "Visualizations"]
    )
    
    if page == "Dashboard":
        show_dashboard()
    elif page == "Predictions":
        show_predictions()
    elif page == "Data Upload":
        show_data_upload()
    elif page == "Model Retraining":
        show_model_retraining()
    elif page == "Visualizations":
        show_visualizations()

def show_dashboard():
    st.header("📊 Dashboard")
    
    # Model information
    model_info = get_model_info()
    if model_info:
        st.subheader("Model Information")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.info(f"**Model Type:** {model_info.get('model_type', 'Unknown')}")
            st.info(f"**Number of Classes:** {model_info.get('num_classes', 0)}")
            st.info(f"**Image Size:** {model_info.get('img_size', 'Unknown')}")
        
        with col2:
            st.info(f"**Total Parameters:** {model_info.get('total_parameters', 0):,}")
            st.info(f"**Training Date:** {model_info.get('training_date', 'Unknown')}")
            st.info(f"**Pretrained:** {model_info.get('pretrained', False)}")
        
        if 'class_names' in model_info:
            st.subheader("Supported Classes")
            st.write(", ".join(model_info['class_names']))
    
    # Performance metrics
    metrics = get_metrics()
    if metrics:
        st.subheader("Performance Metrics")
        create_metrics_dashboard(metrics)
        create_performance_chart(metrics)
    
    # Training status
    st.subheader("Training Status")
    create_training_progress_chart()

def show_predictions():
    st.header("🔮 Image Predictions")
    
    # Single image prediction
    st.subheader("Single Image Prediction")
    
    uploaded_file = st.file_uploader(
        "Choose an image file",
        type=['png', 'jpg', 'jpeg', 'gif', 'bmp'],
        key="single_prediction"
    )
    
    if uploaded_file is not None:
        # Display the uploaded image
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_column_width=True)
        
        # Make prediction
        if st.button("Predict"):
            with st.spinner("Making prediction..."):
                result = predict_image(uploaded_file)
                
                if result and 'success' in result and result['success']:
                    st.success("Prediction completed!")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.metric("Predicted Class", result['prediction'])
                        st.metric("Confidence", f"{result['confidence']:.1%}")
                        st.metric("Confidence Level", result['confidence_level'])
                    
                    with col2:
                        st.subheader("Top Predictions")
                        for i, pred in enumerate(result['top_predictions'][:3]):
                            st.write(f"{i+1}. {pred['class']} ({pred['probability']})")
                    
                    # Confidence visualization
                    fig = go.Figure(data=[
                        go.Bar(
                            x=[pred['class'] for pred in result['top_predictions']],
                            y=[pred['confidence'] for pred in result['top_predictions']],
                            marker_color='lightblue'
                        )
                    ])
                    
                    fig.update_layout(
                        title="Prediction Confidence Scores",
                        xaxis_title="Class",
                        yaxis_title="Confidence",
                        height=400
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.error("Prediction failed. Please try again.")
    
    # Batch prediction
    st.subheader("Batch Image Prediction")
    
    uploaded_files = st.file_uploader(
        "Choose multiple image files",
        type=['png', 'jpg', 'jpeg', 'gif', 'bmp'],
        accept_multiple_files=True,
        key="batch_prediction"
    )
    
    if uploaded_files:
        st.write(f"Uploaded {len(uploaded_files)} images")
        
        if st.button("Predict All"):
            with st.spinner("Making predictions..."):
                results = []
                
                for uploaded_file in uploaded_files:
                    result = predict_image(uploaded_file)
                    if result and 'success' in result and result['success']:
                        results.append({
                            'filename': uploaded_file.name,
                            'prediction': result['prediction'],
                            'confidence': result['confidence']
                        })
                
                if results:
                    st.success(f"Completed {len(results)} predictions!")
                    
                    # Create results table
                    df = pd.DataFrame(results)
                    st.dataframe(df)
                    
                    # Create batch results visualization
                    fig = px.bar(
                        df,
                        x='prediction',
                        y='confidence',
                        color='prediction',
                        title="Batch Prediction Results"
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)

def show_data_upload():
    st.header("📁 Data Upload")
    
    st.info("Upload training data for model retraining. The data should be organized in folders by class.")
    
    uploaded_file = st.file_uploader(
        "Upload training data (ZIP file)",
        type=['zip'],
        key="data_upload"
    )
    
    if uploaded_file is not None:
        st.write(f"Uploaded: {uploaded_file.name}")
        st.write(f"Size: {uploaded_file.size / 1024 / 1024:.2f} MB")
        
        if st.button("Upload Data"):
            with st.spinner("Uploading data..."):
                try:
                    files = {'data': uploaded_file}
                    response = requests.post(f"{API_BASE_URL}/upload", files=files)
                    
                    if response.status_code == 200:
                        result = response.json()
                        st.success("Data uploaded successfully!")
                        st.info(f"File saved as: {result['filepath']}")
                    else:
                        st.error("Upload failed. Please try again.")
                except Exception as e:
                    st.error(f"Upload error: {e}")

def show_model_retraining():
    st.header("🔄 Model Retraining")
    
    st.info("Upload new training data and trigger model retraining.")
    
    uploaded_file = st.file_uploader(
        "Upload training data for retraining (ZIP file)",
        type=['zip'],
        key="retraining_upload"
    )
    
    if uploaded_file is not None:
        st.write(f"Uploaded: {uploaded_file.name}")
        
        if st.button("Start Retraining"):
            with st.spinner("Starting retraining..."):
                result = trigger_retraining(uploaded_file)
                
                if result:
                    st.success("Retraining started successfully!")
                    st.info("You can monitor the progress in the Dashboard.")
                else:
                    st.error("Failed to start retraining. Please try again.")
    
    # Training progress
    st.subheader("Training Progress")
    create_training_progress_chart()

def show_visualizations():
    st.header("📈 Data Visualizations")
    
    # Model performance over time (simulated data)
    st.subheader("Model Performance Over Time")
    
    # Generate sample performance data
    dates = pd.date_range(start='2024-01-01', end='2024-12-31', freq='D')
    performance_data = pd.DataFrame({
        'date': dates,
        'accuracy': np.random.normal(0.92, 0.02, len(dates)),
        'precision': np.random.normal(0.91, 0.02, len(dates)),
        'recall': np.random.normal(0.92, 0.02, len(dates)),
        'f1_score': np.random.normal(0.91, 0.02, len(dates))
    })
    
    # Performance over time chart
    fig = go.Figure()
    
    for metric in ['accuracy', 'precision', 'recall', 'f1_score']:
        fig.add_trace(go.Scatter(
            x=performance_data['date'],
            y=performance_data[metric],
            mode='lines',
            name=metric.replace('_', ' ').title()
        ))
    
    fig.update_layout(
        title="Model Performance Over Time",
        xaxis_title="Date",
        yaxis_title="Score",
        height=500
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Prediction distribution (simulated data)
    st.subheader("Prediction Distribution")
    
    model_info = get_model_info()
    if model_info and 'class_names' in model_info:
        class_names = model_info['class_names']
        
        # Generate sample prediction counts
        prediction_counts = pd.DataFrame({
            'class': class_names,
            'count': np.random.randint(50, 200, len(class_names))
        })
        
        fig = px.pie(
            prediction_counts,
            values='count',
            names='class',
            title="Prediction Distribution by Class"
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Feature importance visualization (simulated)
    st.subheader("Feature Importance Analysis")
    
    # Generate sample feature importance data
    features = ['Color Distribution', 'Texture Patterns', 'Edge Detection', 'Shape Analysis', 'Spatial Features']
    importance = np.random.uniform(0.1, 0.3, len(features))
    
    fig = px.bar(
        x=features,
        y=importance,
        title="Feature Importance in Model Decisions",
        labels={'x': 'Features', 'y': 'Importance Score'}
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Interpretation of features
    st.subheader("Feature Interpretations")
    
    interpretations = {
        "Color Distribution": "The model analyzes color patterns to distinguish between different object categories. This feature is particularly important for natural objects.",
        "Texture Patterns": "Texture analysis helps the model identify surface characteristics, crucial for distinguishing similar objects with different textures.",
        "Edge Detection": "Edge detection enables the model to identify object boundaries and shapes, fundamental for object recognition.",
        "Shape Analysis": "Geometric shape analysis allows the model to classify objects based on their structural characteristics.",
        "Spatial Features": "Spatial relationship analysis helps the model understand the relative positions of different parts within an image."
    }
    
    for feature, interpretation in interpretations.items():
        with st.expander(f"📊 {feature}"):
            st.write(interpretation)

if __name__ == "__main__":
    main()