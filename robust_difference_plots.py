import os
import gc
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# ==================== CONFIGURATION ====================
IMAGE_SIZE = (256, 256) # The target resolution for the images
DPI = 100               # Dots per inch for saving figures

# ==================== 1. LOAD THE FCN DATASET ====================
def load_fcn_dataset():
    """Loads the pre-processed FCN dataset from .npy files."""
    print("=" * 60)
    print("STEP 1: Loading FCN Dataset...")
    print("=" * 60)
    try:
        X = np.load('X_fcn_data.npy')
        y = np.load('y_fcn_labels.npy')
        class_names = np.load('fault_class_names.npy', allow_pickle=True)
        class_names = [str(name) for name in class_names]
        
        print(f"✓ Loaded X with shape: {X.shape}")
        print(f"✓ Loaded y with shape: {y.shape}")
        print(f"✓ Classes: {class_names}")
        return X, y, class_names
    except FileNotFoundError as e:
        print("Error: Dataset files not found! Please ensure .npy files are in the same directory.")
        raise e

# ==================== 2. IMAGE GENERATION FUNCTION ====================

def create_rdp_image(sample_data, healthy_ref, save_path):
    """
    Generates and saves a Robust Difference Plot (RDP) image.
    This method uses robust scaling to handle outliers and amplify differences.
    """
    fig, ax1 = plt.subplots(figsize=(IMAGE_SIZE[0]/DPI, IMAGE_SIZE[1]/DPI), dpi=DPI)
    timesteps = np.arange(sample_data.shape[0])

    # --- ROBUST DIFFERENCE PLOT (RDP) ---
    amp_diff = np.abs(sample_data[:, 0] - healthy_ref[:, 0])
    phase_diff = np.abs(sample_data[:, 1] - healthy_ref[:, 1])
    
    log_amp_diff = np.log1p(amp_diff)
    log_phase_diff = np.log1p(phase_diff)
    
    def robust_scale(series):
        p1 = np.percentile(series, 1)
        p99 = np.percentile(series, 99)
        clipped_series = np.clip(series, p1, p99)
        
        min_val, max_val = np.min(clipped_series), np.max(clipped_series)
        if max_val - min_val > 1e-8:
            return (clipped_series - min_val) / (max_val - min_val)
        return clipped_series - min_val

    robust_amp_diff = robust_scale(log_amp_diff)
    robust_phase_diff = robust_scale(log_phase_diff)
    
    ax1.plot(timesteps, robust_amp_diff, color='purple', linewidth=1.5)
    ax2 = ax1.twinx()
    ax2.plot(timesteps, robust_phase_diff, color='orange', linestyle='--', linewidth=1.5)
            
    ax1.axis('off')
    ax2.axis('off')
    
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    plt.savefig(save_path, dpi=DPI, pad_inches=0)
    plt.close(fig)

# ==================== 3. MAIN EXECUTION ====================
def main():
    """Main function to orchestrate the image dataset creation."""
    X, y, class_names = load_fcn_dataset()

    # --- NEW: STEP 2 - SPLIT DATASET FIRST TO PREVENT LEAKAGE ---
    print("\n" + "=" * 60)
    print("STEP 2: Splitting Data into Train, Validation, and Test Sets...")
    print("=" * 60)
    y_labels_full = np.argmax(y, axis=1)
    
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y_labels_full
    )
    y_temp_labels = np.argmax(y_temp, axis=1)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp_labels
    )
    
    # Free up memory
    del X, y, X_temp, y_temp
    gc.collect()

    print(f"✓ Data split successfully:")
    print(f"  - Training set:   {X_train.shape[0]} samples")
    print(f"  - Validation set: {X_val.shape[0]} samples")
    print(f"  - Test set:       {X_test.shape[0]} samples")

    # --- NEW: STEP 3 - CREATE HEALTHY REFERENCE FROM TRAINING SET ONLY ---
    print("\n" + "=" * 60)
    print("STEP 3: Creating 'No Fault' Reference from TRAINING DATA ONLY...")
    print("=" * 60)
    try:
        healthy_class_name = 'NF' 
        healthy_idx_in_list = class_names.index(healthy_class_name)
        y_train_labels = np.argmax(y_train, axis=1)
        healthy_samples_train = X_train[y_train_labels == healthy_idx_in_list]
        
        if len(healthy_samples_train) == 0:
            raise ValueError(f"No samples for '{healthy_class_name}' found in the training set.")
        
        healthy_reference = np.mean(healthy_samples_train, axis=0)
        print(f"✓ Created average reference from {len(healthy_samples_train)} '{healthy_class_name}' training samples.")
    except (ValueError, IndexError):
        print(f"FATAL: Healthy class '{healthy_class_name}' not found. Cannot generate difference plots.")
        return
        
    # --- NEW: STEP 4 - PROCESS ALL SETS AND SAVE TO STRUCTURED FOLDERS ---
    print("\n" + "=" * 60)
    print("STEP 4: Generating and Saving Images for All Sets...")
    print("=" * 60)
    
    datasets = {
        'train': (X_train, y_train),
        'validation': (X_val, y_val),
        'test': (X_test, y_test)
    }
    
    base_dir = "Image_Dataset"
    rdp_dir = os.path.join(base_dir, "Robust_Difference_Plot")

    for set_name, (X_set, y_set) in datasets.items():
        print(f"\nProcessing '{set_name}' set...")
        set_dir = os.path.join(rdp_dir, set_name)
        
        # Create class subdirectories (e.g., train/NF, train/DLF)
        for class_name in class_names:
            os.makedirs(os.path.join(set_dir, class_name), exist_ok=True)
            
        y_labels_set = np.argmax(y_set, axis=1)
        
        for i in tqdm(range(len(X_set)), desc=f"Generating {set_name} images"):
            class_name = class_names[y_labels_set[i]]
            sample_data = X_set[i]
            
            save_path = os.path.join(set_dir, class_name, f"sample_{set_name}_{i}_RDP.png")
            create_rdp_image(sample_data, healthy_reference, save_path)

    print("\n" + "=" * 60)
    print("✓ RDP Image Dataset Generation Complete!")
    print("=" * 60)
    print(f"All images have been saved to the '{rdp_dir}' directory, split into train/validation/test folders.")

if __name__ == "__main__":
    main()

