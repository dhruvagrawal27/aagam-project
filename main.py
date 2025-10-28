"""
FastAPI application for Land Cover Segmentation using trained DeepLabV3Plus model
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from io import BytesIO
from PIL import Image
import os

# Configuration (must be defined before lifespan function)
MODEL_PATH = "best_model.pth"
N_CLASSES = 7
IMG_SIZE = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Global model variable
model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Load model
    global model
    print(f"Loading model from {MODEL_PATH}...")
    print(f"Using device: {DEVICE}")
    
    # Initialize model architecture (matching your training code)
    model = smp.Unet(
        encoder_name="resnet18",
        encoder_weights=None,
        in_channels=3,
        classes=N_CLASSES,
        activation=None
    )
    
    # Load trained weights
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    
    print("Model loaded successfully!")
    
    yield
    
    # Shutdown: cleanup if needed
    print("Shutting down...")

# Initialize FastAPI app with lifespan
app = FastAPI(title="Land Cover Segmentation API", lifespan=lifespan)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Color mapping for visualization (RGB format)
COLOR_MAP = {
    0: (0, 255, 255),      # Urban - Cyan
    1: (255, 255, 0),      # Agriculture - Yellow
    2: (255, 0, 255),      # Rangeland - Magenta
    3: (0, 255, 0),        # Forest - Green
    4: (0, 0, 255),        # Water - Blue
    5: (255, 255, 255),    # Barren - White
    6: (0, 0, 0)           # Unknown - Black
}

# Class names for legend
CLASS_NAMES = {
    0: "Urban",
    1: "Agriculture",
    2: "Rangeland",
    3: "Forest",
    4: "Water",
    5: "Barren",
    6: "Unknown"
}

def get_transforms():
    """Get the image preprocessing transforms"""
    return A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

def mask_to_rgb(mask_numeric):
    """Convert numeric mask to RGB visualization"""
    h, w = mask_numeric.shape
    rgb_mask = np.zeros((h, w, 3), dtype=np.uint8)
    
    for class_id, color in COLOR_MAP.items():
        rgb_mask[mask_numeric == class_id] = color
    
    return rgb_mask

def predict_image(image_bytes):
    """
    Perform segmentation prediction on input image
    
    Args:
        image_bytes: Raw image bytes
        
    Returns:
        tuple: (original_image_rgb, predicted_mask_rgb)
    """
    # Read image
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Store original size for resizing back
    original_h, original_w = img_rgb.shape[:2]
    
    # Preprocess
    transform = get_transforms()
    augmented = transform(image=img_rgb)
    img_tensor = augmented['image'].unsqueeze(0).to(DEVICE)
    
    # Predict
    with torch.no_grad():
        logits = model(img_tensor)
        pred_mask = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()
    
    # Resize prediction back to original size
    pred_mask_resized = cv2.resize(
        pred_mask.astype(np.uint8), 
        (original_w, original_h), 
        interpolation=cv2.INTER_NEAREST
    )
    
    # Convert to RGB for visualization
    pred_mask_rgb = mask_to_rgb(pred_mask_resized)
    
    return img_rgb, pred_mask_rgb

@app.get("/", response_class=HTMLResponse)
async def read_root():
    """Serve the HTML frontend"""
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "device": str(DEVICE),
        "classes": N_CLASSES
    }

@app.get("/classes")
async def get_classes():
    """Get class information and color mapping"""
    return {
        "classes": CLASS_NAMES,
        "color_map": {k: {"rgb": v, "name": CLASS_NAMES[k]} for k, v in COLOR_MAP.items()}
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Predict segmentation mask for uploaded image
    
    Args:
        file: Uploaded image file
        
    Returns:
        JSON with base64 encoded images
    """
    try:
        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Read image bytes
        image_bytes = await file.read()
        
        # Get prediction
        original_img, pred_mask = predict_image(image_bytes)
        
        # Convert to bytes for response
        # Original image
        original_pil = Image.fromarray(original_img)
        original_buffer = BytesIO()
        original_pil.save(original_buffer, format="PNG")
        original_buffer.seek(0)
        
        # Predicted mask
        pred_pil = Image.fromarray(pred_mask)
        pred_buffer = BytesIO()
        pred_pil.save(pred_buffer, format="PNG")
        pred_buffer.seek(0)
        
        # Return as base64 encoded strings
        import base64
        original_b64 = base64.b64encode(original_buffer.getvalue()).decode()
        pred_b64 = base64.b64encode(pred_buffer.getvalue()).decode()
        
        return {
            "success": True,
            "original_image": f"data:image/png;base64,{original_b64}",
            "predicted_mask": f"data:image/png;base64,{pred_b64}",
            "classes": CLASS_NAMES
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.post("/predict/image")
async def predict_return_image(file: UploadFile = File(...)):
    """
    Predict and return mask as image stream
    
    Args:
        file: Uploaded image file
        
    Returns:
        StreamingResponse with predicted mask image
    """
    try:
        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Read image bytes
        image_bytes = await file.read()
        
        # Get prediction
        _, pred_mask = predict_image(image_bytes)
        
        # Convert to bytes
        pred_pil = Image.fromarray(pred_mask)
        img_buffer = BytesIO()
        pred_pil.save(img_buffer, format="PNG")
        img_buffer.seek(0)
        
        return StreamingResponse(img_buffer, media_type="image/png")
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
