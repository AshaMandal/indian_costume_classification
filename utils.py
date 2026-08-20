import cv2
import numpy as np
from PIL import Image
import requests
from io import BytesIO
import base64

def load_image_from_url(url):
    """Load image from URL"""
    try:
        response = requests.get(url)
        img = Image.open(BytesIO(response.content))
        return img
    except Exception as e:
        print(f"Error loading image from URL: {e}")
        return None

def enhance_image(image):
    """Enhance image quality"""
    # Convert PIL to OpenCV format
    img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    
    # Apply sharpening
    kernel = np.array([[-1,-1,-1],
                       [-1, 9,-1],
                       [-1,-1,-1]])
    sharpened = cv2.filter2D(img_cv, -1, kernel)
    
    # Convert back to PIL
    enhanced = Image.fromarray(cv2.cvtColor(sharpened, cv2.COLOR_BGR2RGB))
    
    return enhanced

def get_image_base64(image):
    """Convert image to base64 string"""
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return img_str

def preprocess_batch(images):
    """Preprocess a batch of images"""
    processed = []
    for img in images:
        img = img.resize((224, 224))
        img_array = np.array(img) / 255.0
        processed.append(img_array)
    return np.array(processed)