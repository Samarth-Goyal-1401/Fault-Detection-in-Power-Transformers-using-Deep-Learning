import os
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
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
        # Ensure class names are standard strings
        class_names = [str(name) for name in class_names]
        
        print(f"✓ Loaded X with shape: {X.shape}")
        print(f"✓ Loaded y with shape: {y.shape}")
        print(f"✓ Classes: {class_names}")
        return X, y, class_names
    except FileNotFoundError as e:
        print("Error: Dataset files not found! Please ensure .npy files are in the same directory.")
        raise e

# ==================== 2. IMAGE GENERATION FUNCTIONS ====================

def create_plot_image(sample_data, save_path, healthy_ref=None):
    """
    Generates and saves a single FRA plot image from numerical data.
    
    Args:
        sample_data (np.array): A single sample of shape (timesteps, 2).
        save_path (str): The full path to save the PNG image.
        healthy_ref (np.array, optional): A healthy reference sample for difference plots.
    """
    fig, ax1 = plt.subplots(figsize=(IMAGE_SIZE[0]/DPI, IMAGE_SIZE[1]/DPI), dpi=DPI)

    amplitude = sample_data[:, 0]
    phase = sample_data[:, 1]
    timesteps = np.arange(len(amplitude))

    # Plot Amplitude
    ax1.plot(timesteps, amplitude, color='blue', linewidth=1.5)

    # Create a second y-axis for Phase
    ax2 = ax1.twinx()
    ax2.plot(timesteps, phase, color='red', linestyle='--', linewidth=1.5)
    
    # If a healthy reference is provided, create a Difference Plot (DP)
    if healthy_ref is not None:
        ax1.plot(timesteps, healthy_ref[:, 0], color='gray', alpha=0.5, linewidth=1)
        ax2.plot(timesteps, healthy_ref[:, 1], color='pink', alpha=0.5, linestyle='--', linewidth=1)
        # Shade the difference for the amplitude
        ax1.fill_between(timesteps, amplitude, healthy_ref[:, 0], color='blue', alpha=0.2)
        
    # --- Make the plot clean for the model (no labels, ticks, etc.) ---
    ax1.set_xticks([])
    ax1.set_yticks([])
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax1.set_xticklabels([])
    ax1.set_yticklabels([])
    ax2.set_xticklabels([])
    ax2.set_yticklabels([])
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.spines['bottom'].set_visible(False)
    ax1.spines['left'].set_visible(False)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.spines['bottom'].set_visible(False)
    ax2.spines['left'].set_visible(False)
    
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    plt.savefig(save_path, dpi=DPI)
    plt.close(fig) # IMPORTANT: Close the figure to free up memory

# ==================== 3. MAIN EXECUTION ====================
def main():
    """Main function to orchestrate the image dataset creation."""
    X, y, class_names = load_fcn_dataset()
    
    y_labels = np.argmax(y, axis=1)

    # --- Find the "Healthy" class to create a reference signal ---
    print("\n" + "=" * 60)
    print("STEP 2: Creating 'Healthy' Reference Signal...")
    print("=" * 60)
    try:
        # Find the index for the "Healthy" or "Normal" class.
        # Edit 'NF' if your healthy class has a different name.
        healthy_class_name = 'NF' 
        healthy_idx = class_names.index(healthy_class_name)
        healthy_samples = X[y_labels == healthy_idx]
        if len(healthy_samples) == 0:
            raise ValueError(f"No samples found for the healthy class: '{healthy_class_name}'")
        
        # Calculate the average of all healthy samples to get a "golden" reference
        healthy_reference = np.mean(healthy_samples, axis=0)
        print(f"✓ Created average reference from {len(healthy_samples)} '{healthy_class_name}' samples.")
    except (ValueError, IndexError):
        print(f"Warning: Healthy class '{healthy_class_name}' not found. Difference Plots will not be generated.")
        healthy_reference = None
        
    # --- Create directory structure ---
    print("\n" + "=" * 60)
    print("STEP 3: Creating Directory Structure...")
    print("=" * 60)
    base_dir = "Image_Dataset"
    op_dir = os.path.join(base_dir, "Original_Plot")
    dp_dir = os.path.join(base_dir, "Difference_Plot")

    for directory in [op_dir, dp_dir]:
        for class_name in class_names:
            os.makedirs(os.path.join(directory, class_name), exist_ok=True)
    print("✓ Directory structure created successfully.")

    # --- Generate and save all images ---
    print("\n" + "=" * 60)
    print(f"STEP 4: Generating {2 * len(X)} images... (This will take a while)")
    print("=" * 60)
    
    for i in tqdm(range(len(X)), desc="Generating Images"):
        class_name = class_names[y_labels[i]]
        sample_data = X[i]
        
        # Save Original Plot (OP)
        op_save_path = os.path.join(op_dir, class_name, f"sample_{i}_OP.png")
        create_plot_image(sample_data, op_save_path)
        
        # Save Difference Plot (DP) if a healthy reference exists
        if healthy_reference is not None:
            dp_save_path = os.path.join(dp_dir, class_name, f"sample_{i}_DP.png")
            create_plot_image(sample_data, dp_save_path, healthy_ref=healthy_reference)

    print("\n" + "=" * 60)
    print("✓ Image Dataset Generation Complete!")
    print("=" * 60)
    print(f"All images have been saved to the '{base_dir}' directory.")

if __name__ == "__main__":
    main()
