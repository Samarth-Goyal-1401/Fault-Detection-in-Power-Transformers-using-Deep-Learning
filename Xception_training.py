#!/usr/bin/env python3
# ==================== ADVANCED XCEPTION TRAINING SCRIPT (COLAB VERSION) ====================
# This script trains a state-of-the-art Xception model on the generated RDP image dataset
# using transfer learning, fine-tuning, and data augmentation to achieve high performance.

# =======================================================================================================
# INSTRUCTIONS FOR GOOGLE COLAB
# =======================================================================================================
#
# 1. SET UP YOUR GOOGLE DRIVE:
#    a. In your Google Drive, create a folder named exactly: Transformer_Fault_Project
#    b. Inside that folder, you should have the 'Image_Dataset' folder that was created by the
#       previous script. The full path should look like:
#       My Drive -> Transformer_Fault_Project -> Image_Dataset -> Robust_Difference_Plot
#
# 2. SET UP THE COLAB NOTEBOOK:
#    a. Go to "Runtime" -> "Change runtime type".
#    b. Under "Hardware accelerator", select "T4 GPU". This is crucial for performance.
#
# 3. RUN THE SCRIPT:
#    a. Copy this script into a single cell and run it.
#    b. Authorize access to your Google Drive when prompted.
#
# The script will load the images, train the model, and save all results to a new
# 'xception_training_results' folder in your project directory.
#
# =======================================================================================================

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ==================== MOUNT GOOGLE DRIVE & SETUP PATHS ====================
from google.colab import drive
drive.mount('/content/drive')

PROJECT_PATH = '/content/drive/MyDrive/Transformer_Fault_Project'
IMAGE_DATASET_PATH = os.path.join(PROJECT_PATH, 'Image_Dataset', 'Robust_Difference_Plot')
OUTPUT_DIR = os.path.join(PROJECT_PATH, 'xception_training_results')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================== CONFIGURATION ====================
IMG_SIZE = (256, 256)
BATCH_SIZE = 32 # Adjust based on Colab GPU memory (16 or 32 is usually safe)
INITIAL_EPOCHS = 15
FINE_TUNE_EPOCHS = 10

# ==================== 1. LOAD IMAGE DATA ====================
print("=" * 60)
print("STEP 1: Loading Image Datasets...")
print("=" * 60)

train_dir = os.path.join(IMAGE_DATASET_PATH, 'train')
val_dir = os.path.join(IMAGE_DATASET_PATH, 'validation')
test_dir = os.path.join(IMAGE_DATASET_PATH, 'test')

# Use TensorFlow's utility to load images from directories
train_dataset = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    shuffle=True,
    batch_size=BATCH_SIZE,
    image_size=IMG_SIZE
)

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    val_dir,
    shuffle=False,
    batch_size=BATCH_SIZE,
    image_size=IMG_SIZE
)

test_dataset = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    shuffle=False,
    batch_size=BATCH_SIZE,
    image_size=IMG_SIZE
)

class_names = train_dataset.class_names
print(f"Found {len(class_names)} classes: {class_names}")

# Configure dataset for performance
AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.prefetch(buffer_size=AUTOTUNE)
validation_dataset = validation_dataset.prefetch(buffer_size=AUTOTUNE)
test_dataset = test_dataset.prefetch(buffer_size=AUTOTUNE)

# ==================== 2. BUILD THE MODEL (TRANSFER LEARNING) ====================
print("\n" + "=" * 60)
print("STEP 2: Building Xception Model with Transfer Learning...")
print("=" * 60)

# --- Data Augmentation Layers ---
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2),
])

# --- Load the pre-trained Xception base ---
base_model = keras.applications.Xception(
    weights='imagenet',
    input_shape=IMG_SIZE + (3,),
    include_top=False # Do not include the final ImageNet classifier
)
base_model.trainable = False # Freeze the base model initially

# --- Create the full model ---
inputs = keras.Input(shape=IMG_SIZE + (3,))
x = data_augmentation(inputs)
x = tf.keras.applications.xception.preprocess_input(x) # Pre-processing specific to Xception
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.5)(x) # Add dropout for regularization
outputs = layers.Dense(len(class_names), activation='softmax')(x)
model = keras.Model(inputs, outputs)

model.summary()

# ==================== 3. INITIAL TRAINING (TOP LAYERS ONLY) ====================
print("\n" + "=" * 60)
print(f"STEP 3: Initial Training for {INITIAL_EPOCHS} Epochs...")
print("=" * 60)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    train_dataset,
    epochs=INITIAL_EPOCHS,
    validation_data=validation_dataset
)

# ==================== 4. FINE-TUNING ====================
print("\n" + "=" * 60)
print(f"STEP 4: Fine-Tuning for {FINE_TUNE_EPOCHS} Epochs...")
print("=" * 60)

# Unfreeze the top layers of the base model
base_model.trainable = True
# Let's fine-tune from this layer onwards
fine_tune_at = 100 
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

# Re-compile the model with a very low learning rate
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-5),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Callbacks for fine-tuning
checkpoint_path = os.path.join(OUTPUT_DIR, "best_model.weights.h5")
model_checkpoint = keras.callbacks.ModelCheckpoint(
    filepath=checkpoint_path,
    save_weights_only=True,
    monitor='val_accuracy',
    mode='max',
    save_best_only=True
)
early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_accuracy',
    patience=10,
    restore_best_weights=True
)

# Continue training
history_fine_tune = model.fit(
    train_dataset,
    epochs=INITIAL_EPOCHS + FINE_TUNE_EPOCHS,
    initial_epoch=history.epoch[-1],
    validation_data=validation_dataset,
    callbacks=[model_checkpoint, early_stopping]
)

# ==================== 5. FINAL EVALUATION ====================
print("\n" + "=" * 60)
print("STEP 5: Final Evaluation on Test Set...")
print("=" * 60)

# Load best weights if they were saved
if os.path.exists(checkpoint_path):
    model.load_weights(checkpoint_path)
    print("✓ Best model weights loaded for final evaluation.")

# Evaluate on the test set
loss, accuracy = model.evaluate(test_dataset)
print(f"\n--- FINAL TEST RESULTS ---")
print(f"Test Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Test Loss:      {loss:.4f}")

# Generate predictions for detailed report and confusion matrix
y_pred_probs = model.predict(test_dataset)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = np.concatenate([y for x, y in test_dataset], axis=0)

print('\n--- Detailed Classification Report ---')
print(classification_report(y_true, y_pred, target_names=class_names))

# --- Plot Confusion Matrix ---
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix')
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
plt.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrix.png'))
plt.show()

print('\n✅ Training and evaluation complete!')
print(f'📁 All outputs saved in: {OUTPUT_DIR}')
