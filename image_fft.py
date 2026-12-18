import os
import glob
import cv2
import numpy as np
import matplotlib.pyplot as plt

from scipy import ndimage
from skimage import feature

from lib import paths

# Images im working with
IMG = "IMG_0277"
SUBAPERATURE_DIR = os.path.join(paths.DATA_RAW_DIR, IMG, "viewpoints_13px")
view_paths = sorted(glob.glob(os.path.join(SUBAPERATURE_DIR, "*.png")))

H = 431
W = 620

VIEWS = 13

"""
Performing FFT over images
"""
def fft(img, n):

    # Convert to gray scale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img

    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)

    magnitude_spectrum = 20 * np.log(np.abs(fshift))

    mask, image_filtered = high_pass_filter(fshift)

    plt.figure(figsize=(12, 10))
    plt.subplot(221), plt.imshow(gray, cmap='gray'), plt.title('Original Image')
    plt.subplot(222), plt.imshow(magnitude_spectrum, cmap='gray'), plt.title('Magnitude Spectrum')
    plt.subplot(223), plt.imshow(mask, cmap='gray'), plt.title('High-Pass Mask')
    plt.subplot(224), plt.imshow(image_filtered, cmap='gray'), plt.title('High-Pass Filtered Image')
    plt.suptitle(f"High-Pass DFT on Image {n}")
    plt.tight_layout()
    plt.show()

    return image_filtered

"""
Remove the low frequencies in the center.
Keep the high frequencies (edges) of a centered spectrum
"""
def high_pass_filter(fshift, radius=10):

    rows, cols = fshift.shape
    crow, ccol = rows // 2, cols // 2

    # Circular mask
    y, x = np.ogrid[:rows, :cols]
    mask = ((y - crow) ** 2 + (x - ccol) ** 2 > radius ** 2).astype(np.float32)

    # Square mask
    # mask = np.ones((rows, cols), np.float32)
    # mask[crow - half_size:crow + half_size, ccol - half_size:ccol + half_size] = 0

    fshift_masked = fshift * mask

    f_ishift = np.fft.ifftshift(fshift_masked)
    image_filtered = np.abs(np.fft.ifft2(f_ishift))

    image_filtered = cv2.normalize(
        image_filtered,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    return mask, image_filtered


"""
Applying various edge detection methods. (Sobel, Prewitt, Roberts)
"""
def edge_detection(img, n):

    img = img.astype(np.float64)

    # Apply a gaussian blur to smooth out noise
    img = cv2.GaussianBlur(img, (5, 5), 1.4)

    # SOBEL
    sobelx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)  # Horizontal edges
    sobely = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)  # Vertical edges
    
    # Compute gradient magnitude
    gradient_magnitude = cv2.magnitude(sobelx, sobely)
    
    # Convert to uint8
    gradient_magnitude = cv2.convertScaleAbs(gradient_magnitude)
    

    # CANNY (8-bit input)
    edges = cv2.Canny(img.astype(np.uint8), threshold1=10, threshold2=50)
    
    # Display result
    images = [img, gradient_magnitude, edges]
    titles = ["Grayscale Image + Gaussian Blur", "Sobel Edge Detection", "Canny Edge Detection"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))

    for ax, im, title in zip(axes, images, titles):
        ax.imshow(im, cmap='gray')
        ax.set_title(title)
        ax.axis('off')

    plt.suptitle(f"Edge Detection on Image {n}")
    # plt.tight_layout()
    plt.show()
    
    


def main():

    n = 84      # center image
    m = 141     # highest pixel dif (10, 11 -- 9%)

    # Check that the index is les)s than the total images
    if n >= len(view_paths) or m >= len(view_paths):
        raise IndexError(
            f"n={n}, m={m} out of range: only {len(view_paths)} views (0-{len(view_paths) - 1})"
        )

    # Load images (in gray scale)
    img1 = cv2.imread(view_paths[n], cv2.IMREAD_GRAYSCALE)
    img2 = cv2.imread(view_paths[m], cv2.IMREAD_GRAYSCALE)

    filtered_img1 = fft(img1, n)
    filtered_img2 = fft(img2, m)

    edge_detection(filtered_img1, n)
    edge_detection(filtered_img2, m)



if __name__=="__main__":
    main()