import os
import cv2
import numpy as np
from PIL import Image, ImageOps


def extract_spider_contour(
    image_input,
    target_size: int = 518,
    pad_fill: tuple = (255, 255, 255),
    invert_contour: bool = True
):
    """
    Extracts a high-contrast structural contour/silhouette from a dorsal spider image.
    
    Args:
        image_input: PIL Image or file path string.
        target_size: Final output square dimension (e.g., 224 for DINO/CLIP).
        pad_fill: RGB background color for letterbox padding.
        invert_contour: If True, produces black outlines on a white canvas (recommended
                        for vision backbones pretrained on light backgrounds).
    Returns:
        PIL.Image in RGB mode of shape (target_size, target_size, 3).
    """
    # 1. Load image and correct EXIF orientation
    if isinstance(image_input, str):
        pil_img = Image.open(image_input)
    else:
        pil_img = image_input

    pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")

    # 2. Aspect-ratio preserving resize (Letterboxing to target_size)
    pil_img.thumbnail((target_size, target_size), Image.Resampling.LANCZOS)
    padded_img = Image.new("RGB", (target_size, target_size), pad_fill)
    left = (target_size - pil_img.width) // 2
    top = (target_size - pil_img.height) // 2
    padded_img.paste(pil_img, (left, top))

    # Convert to OpenCV BGR/Grayscale format
    np_img = np.array(padded_img)
    gray = cv2.cvtColor(np_img, cv2.COLOR_RGB2GRAY)

    # 3. Edge-preserving noise filtering
    # Smooths out fabric/paper background grain while keeping spider leg/carapace edges sharp
    filtered = cv2.bilateralFilter(gray, d=5, sigmaColor=75, sigmaSpace=75)

    # 4. Multi-stage edge detection
    # Step A: Canny edges
    canny = cv2.Canny(filtered, threshold1=40, threshold2=130)

    # Step B: Otsu thresholding to capture body silhouette boundaries
    _, otsu_thresh = cv2.threshold(filtered, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    body_contours, _ = cv2.findContours(otsu_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Step C: Draw main structural contours
    contour_mask = np.zeros((target_size, target_size), dtype=np.uint8)
    cv2.drawContours(contour_mask, body_contours, -1, color=255, thickness=1)

    # Step D: Fuse Canny fine details (legs/spines) with body boundary
    combined_edges = cv2.bitwise_or(canny, contour_mask)

    # Slight dilation to connect broken leg segments
    kernel = np.ones((2, 2), np.uint8)
    dilated_edges = cv2.dilate(combined_edges, kernel, iterations=1)

    # 5. Format to 3-Channel output
    if invert_contour:
        # Black contours on a clean white background (RGB: [255, 255, 255])
        final_contour = cv2.bitwise_not(dilated_edges)
        output_rgb = cv2.cvtColor(final_contour, cv2.COLOR_GRAY2RGB)
    else:
        # White contours on a black background
        output_rgb = cv2.cvtColor(dilated_edges, cv2.COLOR_GRAY2RGB)

    return Image.fromarray(output_rgb)