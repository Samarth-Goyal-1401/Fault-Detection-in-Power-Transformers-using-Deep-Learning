import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import pandas as pd
import os
from PIL import Image
import matplotlib.pyplot as plt
import re
import io

# --- Configuration (Hardcoded to match training environment) ---
# These values must be an exact match to the script used for training.
IMG_SIZE = (299, 299)
CLASS_NAMES = ['DLF', 'IDF', 'LCF', 'NF', 'RDF', 'SCF'] # Alphabetical order is crucial

# --- File Paths and Constants ---
MODEL_WEIGHTS_PATH = "best_model.weights.h5" # The app will look for this weights file
HEALTHY_REF_PATH = "healthy_reference.npy"
DPI = 100

# ==============================================================================
# MODEL ARCHITECTURE
# ==============================================================================
def build_xception_model(input_shape, num_classes):
    """
    Builds the Xception model architecture. This MUST be an exact replica
    of the model structure used during training to load the weights correctly.
    """
    data_augmentation = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ], name="data_augmentation")

    base_model = keras.applications.Xception(
        weights='imagenet', input_shape=input_shape, include_top=False
    )
    base_model.trainable = False # Set to false for inference

    inputs = keras.Input(shape=input_shape)
    x = data_augmentation(inputs)
    x = tf.keras.applications.xception.preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    model = keras.Model(inputs, outputs)
    return model

# ==============================================================================
# COMPLETE PREPROCESSING FUNCTION FOR RAW DATA FILES
# ==============================================================================
def preprocess_raw_data_for_inference(df, healthy_reference):
    """
    Takes a raw DataFrame and performs the complete preprocessing pipeline to
    generate a single "Robust Difference Plot" image as a NumPy array.
    """
    st.write("Step 1: Parsing and Cleaning Raw Data...")
    if not pd.to_numeric(df.iloc[0, 0], errors='coerce'):
        df = df.iloc[1:]

    pattern = re.compile(r'\((.*?)dB,(.*?)°\)')
    parsed_data = df.iloc[:, 1].astype(str).str.extract(pattern)
    
    processed_df = pd.DataFrame({
        'frequency': pd.to_numeric(df.iloc[:, 0], errors='coerce'),
        'amplitude': pd.to_numeric(parsed_data[0], errors='coerce'),
        'phase': pd.to_numeric(parsed_data[1], errors='coerce')
    })
    
    processed_df.dropna(inplace=True)
    processed_df.sort_values(by='frequency', inplace=True)
    
    fcn_data = processed_df[['amplitude', 'phase']].values.astype(np.float32)

    # --- SAFETY CHECK: Enforce consistent length via padding or truncating ---
    expected_length = healthy_reference.shape[0]
    if fcn_data.shape[0] > expected_length:
        st.warning(f"Input data has {fcn_data.shape[0]} rows, truncating to {expected_length}.")
        fcn_data = fcn_data[:expected_length, :]
    elif fcn_data.shape[0] < expected_length:
        st.warning(f"Input data has {fcn_data.shape[0]} rows, padding to {expected_length}.")
        pad_width = expected_length - fcn_data.shape[0]
        # Pad with the edge value to avoid creating sharp artifacts
        fcn_data = np.pad(fcn_data, ((0, pad_width), (0, 0)), mode='edge')

    st.write("Step 2: Transforming Signal to RDP Format...")
    amp_diff = np.abs(fcn_data[:, 0] - healthy_reference[:, 0])
    phase_diff = np.abs(fcn_data[:, 1] - healthy_reference[:, 1])
    
    log_amp_diff = np.log1p(amp_diff)
    log_phase_diff = np.log1p(phase_diff)
    
    def robust_scale(series):
        p1, p99 = np.percentile(series, [1, 99])
        clipped = np.clip(series, p1, p99)
        min_val, max_val = clipped.min(), clipped.max()
        if max_val - min_val > 1e-8:
            return (clipped - min_val) / (max_val - min_val)
        return clipped - min_val

    robust_amp_diff = robust_scale(log_amp_diff)
    robust_phase_diff = robust_scale(log_phase_diff)

    st.write("Step 3: Generating Final Image...")
    fig, ax1 = plt.subplots(figsize=(IMG_SIZE[0]/DPI, IMG_SIZE[1]/DPI), dpi=DPI)
    timesteps = np.arange(fcn_data.shape[0])
    
    # --- CORRECTED: Plot both signals on the SAME axis to preserve relative magnitude ---
    ax1.plot(timesteps, robust_amp_diff, color='purple', linewidth=1.5)
    ax1.plot(timesteps, robust_phase_diff, color='orange', linestyle='--', linewidth=1.5)
            
    ax1.axis('off')
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=DPI, pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    
    image = Image.open(buf).convert('RGB')
    image_array = np.array(image)
    buf.close()
    
    return image_array

# ==============================================================================
# STREAMLIT APP UI AND LOGIC
# ==============================================================================
def app():
    st.set_page_config(page_title="Transformer Fault Prediction", layout="wide")
    st.title("Xception-based Power Transformer Fault Prediction")

    @st.cache_resource
    def load_resources():
        if not all(os.path.exists(p) for p in [MODEL_WEIGHTS_PATH, HEALTHY_REF_PATH]):
            st.error("Fatal Error: Required files ('best_model.weights.h5', 'healthy_reference.npy') not found.")
            st.stop()
        
        model = build_xception_model(input_shape=IMG_SIZE + (3,), num_classes=len(CLASS_NAMES))
        model.load_weights(MODEL_WEIGHTS_PATH)
        
        healthy_reference = np.load(HEALTHY_REF_PATH)
        return model, healthy_reference

    model, healthy_reference = load_resources()
    st.sidebar.success("Model and resources loaded!")

    st.sidebar.header("Upload Data")
    uploaded_file = st.sidebar.file_uploader(
        "Upload a raw data file (.csv, .xlsx) or a pre-processed RDP image (.png, .jpg)",
        type=["csv", "xlsx", "png", "jpg"]
    )

    if uploaded_file is not None:
        try:
            file_extension = os.path.splitext(uploaded_file.name)[1].lower()
            image_array = None

            if file_extension in ['.png', '.jpg']:
                st.sidebar.info("Processing uploaded image...")
                image = Image.open(uploaded_file).convert('RGB').resize(IMG_SIZE)
                image_array = np.array(image)
                st.sidebar.image(image_array, caption="Uploaded Image Preview", use_column_width=True)
            
            elif file_extension in ['.csv', '.xlsx']:
                st.sidebar.info("Processing raw data file...")
                with st.spinner('Running full preprocessing pipeline...'):
                    df = pd.read_csv(uploaded_file, header=None) if file_extension == '.csv' else pd.read_excel(uploaded_file, header=None)
                    image_array = preprocess_raw_data_for_inference(df, healthy_reference)
                st.sidebar.image(image_array, caption="Generated RDP Image", use_column_width=True)

            if image_array is not None:
                with st.spinner('Predicting fault...'):
                    input_tensor = np.expand_dims(image_array, axis=0)
                    predictions = model.predict(input_tensor)
                    
                predicted_class_index = np.argmax(predictions[0])
                predicted_fault = CLASS_NAMES[predicted_class_index]
                confidence = predictions[0][predicted_class_index]

                st.subheader("Prediction Result")
                st.metric(label="Predicted Fault Type", value=f"{predicted_fault}", delta=f"{confidence*100:.2f}% Confidence")
                
                st.subheader("All Prediction Probabilities")
                pred_df = pd.DataFrame(predictions.T, index=CLASS_NAMES, columns=['Probability'])
                st.bar_chart(pred_df)

        except Exception as e:
            st.error(f"An error occurred: {e}")
            
if __name__ == "__main__":
    app()
