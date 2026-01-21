import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from io import BytesIO
from PIL import Image

def create_2d_plot_image(df: pd.DataFrame, img_size=(299, 299)):
    """
    Converts a pandas DataFrame into a 2D plot (image) and returns it as a NumPy array.
    This simulates the "Robust Difference Plot" creation process.
    
    Args:
        df (pd.DataFrame): The input data from a CSV or Excel file.
        img_size (tuple): The target size of the output image (width, height).
        
    Returns:
        np.ndarray: A NumPy array representing the 2D plot image, suitable for Xception model input.
    """
    # Create a figure and axes without displaying it
    fig, ax = plt.subplots(figsize=(img_size[0]/100, img_size[1]/100), dpi=100)
    
    # Plot the data
    # We assume the first column is x-axis (or index) and subsequent columns are features
    # Change this logic if your data format is different
    # Here we plot the first two columns similar to your sample image
    num_cols = df.shape[1]
    if num_cols > 1:
        ax.plot(df.iloc[:, 0], df.iloc[:, 1], color='purple', linestyle='-')
    if num_cols > 2:
        ax.plot(df.iloc[:, 0], df.iloc[:, 2], color='orange', linestyle='--')
        
    # We plot the data without axes or labels to create a 'pure' image like your training data
    ax.axis('off')
    ax.set_xticks([])
    ax.set_yticks([])
    
    # Save the plot to a BytesIO buffer
    buf = BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
    buf.seek(0)
    
    # Use PIL to open the image and convert it to a NumPy array
    image = Image.open(buf)
    image = image.resize(img_size) # Ensure the image is the correct size
    image_array = np.array(image.convert('RGB'))
    
    # Close the plot to free up memory
    plt.close(fig)
    
    return image_array
