# Land Cover Segmentation Web Application

A FastAPI-based web application for satellite image segmentation using a trained U-Net model with ResNet18 encoder. Upload satellite images and get real-time land cover predictions with 7 different classes.

## 🌟 Features

- **AI-Powered Segmentation**: Uses U-Net with ResNet18 encoder
- **7 Land Cover Classes**: Urban, Agriculture, Rangeland, Forest, Water, Barren, Unknown
- **Interactive Web UI**: Beautiful, responsive interface with drag-and-drop upload
- **Real-time Predictions**: Fast inference on uploaded images
- **Color-coded Results**: Easy-to-understand visualization with legend

## 📋 Prerequisites

- Python 3.8 or higher (Python 3.12 recommended)
- CUDA-capable GPU (optional, but recommended for faster inference)
- Trained model file: `best_model.pth` in the project directory

## ⚠️ Important: How to Run the Application

**DO NOT** use Live Server or open `index.html` directly in a browser!

❌ **This WILL NOT work:**
```
Opening index.html with Live Server (http://127.0.0.1:5500/index.html)
Opening index.html directly in browser (file:///F:/BDA/index.html)
```

**Why?** The application needs both a backend API server (FastAPI) and a frontend. Opening `index.html` directly will cause errors like:
- "Unable to connect to the API"
- "404 Not Found" errors
- "CORS" errors

✅ **You MUST run the FastAPI server first**, which serves both the API and the frontend.

## 🚀 Quick Start (Easy Method)

### Windows Users:

**Simply double-click `start_server.bat`**

Then open your browser to: **http://localhost:8000**

That's it! The application is now running.

---

---

## 🚀 Installation

### 1. Verify Files

Make sure you have these files in your `F:\BDA\` directory:
```
F:\BDA\
├── best_model.pth      # Your trained model (REQUIRED)
├── main.py             # FastAPI backend
├── index.html          # Frontend interface
├── requirements.txt    # Python dependencies
├── start_server.bat    # Quick start script (Windows)
└── README.md          # This file
```

### 2. Install Python Dependencies

Open PowerShell in the `F:\BDA` directory and run:

```powershell
pip install -r requirements.txt
```

**Note:** If you don't have a CUDA-capable GPU, the application will automatically use CPU (it will just be slower).

---

## 🎯 How to Run the Application

### Method 1: Using the Batch File (Easiest - Windows)

1. **Double-click** `start_server.bat`
2. A command window will open showing the server starting
3. Wait for the message: `Application startup complete`
4. Open your browser to: **http://localhost:8000**

### Method 2: Using Command Line

**PowerShell:**
```powershell
cd F:\BDA
python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

**Command Prompt:**
```cmd
cd F:\BDA
python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

Then open your browser to: **http://localhost:8000**

### Method 3: Using Python Directly

```powershell
cd F:\BDA
python main.py
```

Then open your browser to: **http://localhost:8000**

---

## 🌐 Accessing the Application

Once the server is running, you should see:
```
INFO:     Started server process [XXXX]
INFO:     Waiting for application startup.
Loading model from best_model.pth...
Using device: cpu  # or cuda
Model loaded successfully!
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```

**Now open your browser and go to:**
- **http://localhost:8000** (recommended)
- **http://127.0.0.1:8000** (alternative)

**✅ You should see the web interface with the title "Land Cover Segmentation"**

---

## 🎨 Using the Application

## 🎨 Using the Application

### Step 1: Upload Image
   - Click "📁 Choose Image" button or drag and drop a satellite image
   - Supported formats: JPG, PNG
   - You'll see a preview of your image

### Step 2: Predict
   - Click the "🔮 Predict Segmentation" button
   - Wait for the model to process (usually takes 1-3 seconds)
   - A loading spinner will show progress

### Step 3: View Results
   - See the original image and predicted segmentation mask side-by-side
   - Check the color legend to understand the classification
   - Each color represents a different land cover class

---

## 🎨 Land Cover Classes

| Class | Color | RGB Value | Description |
|-------|-------|-----------|-------------|
| **Urban** | 🔵 Cyan | (0, 255, 255) | Built-up areas, cities, roads |
| **Agriculture** | 🟡 Yellow | (255, 255, 0) | Farmlands, crops |
| **Rangeland** | 🟣 Magenta | (255, 0, 255) | Grasslands, shrubs |
| **Forest** | 🟢 Green | (0, 255, 0) | Tree-covered areas |
| **Water** | 🔵 Blue | (0, 0, 255) | Lakes, rivers, oceans |
| **Barren** | ⚪ White | (255, 255, 255) | Desert, rocky areas |
| **Unknown** | ⚫ Black | (0, 0, 0) | Unclassified areas |

---

## ❌ Common Issues & Solutions

### Issue 1: "Unable to connect to the API"

**Problem:** You opened `index.html` directly or used Live Server instead of running the FastAPI server.

**Solution:**
1. **STOP** trying to open `index.html` directly
2. Close any Live Server sessions
3. Run the FastAPI server using one of the methods above
4. Access the app at **http://localhost:8000**

---

### Issue 2: Server keeps shutting down immediately

**Problem:** The server starts but closes right away.

**Solution:** Use the batch file:
```
Double-click start_server.bat (Windows)
```
Or use uvicorn directly:
```powershell
python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

---

### Issue 3: "404 Not Found" or "405 Method Not Allowed" errors

**Problem:** Accessing the wrong URL or the server isn't running.

**Check:**
1. Make sure the server is running (you should see "Application startup complete")
2. Access at **http://localhost:8000** (not 127.0.0.1:5500 or file://)
3. Check if port 8000 is available:
   ```powershell
   Test-NetConnection -ComputerName localhost -Port 8000 -InformationLevel Quiet
   ```
   Should return: `True`

---

### Issue 4: Model Not Found Error

**Error:** `FileNotFoundError: Model file not found: best_model.pth`

**Solution:** 
- Make sure `best_model.pth` is in the same directory as `main.py`
- Check the file name (it's case-sensitive)

---

### Issue 5: CUDA Out of Memory

**Error:** `RuntimeError: CUDA out of memory`

**Solutions:**
1. The app will automatically use CPU if CUDA fails
2. Or force CPU mode by editing `main.py`:
   ```python
   DEVICE = torch.device("cpu")
   ```

---

### Issue 6: Module Import Errors

**Error:** `ModuleNotFoundError: No module named 'segmentation_models_pytorch'`

**Solution:** 
```powershell
pip install -r requirements.txt
```

---

### Issue 7: Port Already in Use

**Error:** `OSError: [Errno 48] Address already in use`

**Solution:**
```powershell
# Find process using port 8000
Get-NetTCPConnection -LocalPort 8000 | Select-Object -ExpandProperty OwningProcess

# Kill the process (replace XXXX with process ID from above)
Stop-Process -Id XXXX -Force
```

Or use a different port:
```powershell
python -m uvicorn main:app --host 0.0.0.0 --port 8001
```
Then access at: http://localhost:8001

---

## 🔧 API Endpoints

If you want to use the API directly:

### Health Check
```
GET http://localhost:8000/health
```
Returns API status and model information.

### Get Classes
```
GET http://localhost:8000/classes
```
Returns class names and color mappings.

### Predict (JSON Response)
```
POST http://localhost:8000/predict
Content-Type: multipart/form-data
Field: file (image file)
```
Returns base64-encoded results in JSON format.

### Predict (Image Response)
```
POST http://localhost:8000/predict/image
Content-Type: multipart/form-data
Field: file (image file)
```
Returns the segmentation mask as a PNG image directly.

---

## 📊 Model Information

- **Architecture**: U-Net
- **Encoder**: ResNet18
- **Input Size**: 256x256 (automatically resized)
- **Output**: 7-class segmentation mask
- **Training Dataset**: DeepGlobe Land Cover Classification

---

## 🛠️ Configuration

You can modify these settings in `main.py`:

```python
MODEL_PATH = "best_model.pth"      # Path to model file
N_CLASSES = 7                       # Number of classes
IMG_SIZE = 256                      # Input image size
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

---

## 📝 Project Structure

```
F:\BDA\
│
├── best_model.pth          # Trained U-Net model weights
├── main.py                 # FastAPI backend application
├── index.html              # Frontend web interface
├── requirements.txt        # Python dependencies
├── start_server.bat        # Quick start script (Windows)
└── README.md              # Documentation (this file)
```

---

## 🎓 How It Works

1. **Backend (main.py)**:
   - FastAPI server handles HTTP requests
   - Loads the trained U-Net model on startup
   - Preprocesses uploaded images (resize, normalize)
   - Runs inference to generate segmentation masks
   - Converts numeric masks to color-coded RGB images
   - Returns results as base64-encoded images

2. **Frontend (index.html)**:
   - Beautiful, responsive web interface
   - Handles image upload with drag-and-drop
   - Sends images to backend API via fetch
   - Displays results side-by-side with legend
   - Shows loading states and error messages

3. **Model (best_model.pth)**:
   - U-Net architecture with ResNet18 encoder
   - Trained on DeepGlobe dataset
   - 7-class semantic segmentation
   - Input: 256x256 RGB images
   - Output: 256x256 class predictions

---

## 💡 Tips for Best Results

- Use satellite images similar to the training data (aerial/satellite view)
- Images are automatically resized to 256x256 for inference
- Results are resized back to original dimensions
- GPU inference is 10-50x faster than CPU
- The model works best on clear, high-quality satellite imagery

---

## 🤝 Troubleshooting Checklist

Before asking for help, verify:

- [ ] Python 3.8+ is installed
- [ ] All dependencies are installed (`pip install -r requirements.txt`)
- [ ] `best_model.pth` exists in the same folder as `main.py`
- [ ] FastAPI server is running (check terminal for "Application startup complete")
- [ ] Accessing **http://localhost:8000** (not Live Server or file://)
- [ ] Port 8000 is not being used by another application
- [ ] No firewall blocking localhost connections

---

## 📄 License

This project is provided as-is for educational and research purposes.

## 🎓 Credits

- **Segmentation Models PyTorch**: https://github.com/qubvel/segmentation_models.pytorch
- **FastAPI**: https://fastapi.tiangolo.com/
- **DeepGlobe Dataset**: http://deepglobe.org/

---

## 🆘 Still Having Issues?

If you're still having problems:

1. Check the terminal/command window for error messages
2. Verify the server shows "Application startup complete"
3. Test the health endpoint: http://localhost:8000/health
4. Make sure you're accessing http://localhost:8000 (not Live Server!)
5. Check firewall/antivirus settings

**Remember:** Always run the FastAPI server first, then access the web interface through your browser at http://localhost:8000! 🚀