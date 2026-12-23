import numpy as np
import skimage
from skimage import color, morphology, filters, measure
def classical_mask(image: np.ndarray, radius:int, min_pixels:int) -> np.ndarray:
    """Classical image processing to detect cracks in a photo.
    
    Args:
        image: (H, W, 3) float32 RGB, values 0-255.
        radius: Radius of the disk-shaped structuring element for morphological operations.
        min_pixels: Minimum number of pixels required to consider a detected region as a crack.
    
    Returns:
        (H, W) bool: Binary mask indicating detected cracks.
    """
    gray = color.rgb2gray(image)
    selem = morphology.disk(radius)
    black_tophat = morphology.black_tophat(gray, selem)
    
    threshold = filters.threshold_otsu(black_tophat)
    
    mask = black_tophat > threshold
    mask = morphology.remove_small_objects(mask, max_size=min_pixels-1, connectivity=2)
    
    return mask
 