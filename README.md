# 🧠 Brain Tumor Detection API (FastAPI + CNN + Vision Transformer)

This project provides an **AI-powered web API** for detecting brain tumors from MRI images.  
It combines the power of **Convolutional Neural Networks (CNN)** and **Vision Transformers (ViT)** to deliver accurate classification between **tumor** and **healthy** brain scans.

---

## 🚀 Overview

The system allows users to upload MRI images and get an instant diagnosis prediction.  
The backend is implemented using **FastAPI**, which ensures high performance and easy integration with frontend applications.

Users can choose between two different models for prediction, allowing flexibility based on use case requirements.

---

## 🧩 Model Architecture

The project includes **two deep learning models**:

### 1. **CNN Model** (`CNN_TUMOR`)
   - Built using **PyTorch**
   - Extracts spatial and texture-based features from MRI scans
   - Architecture:
     - Input shape: `(3, 256, 256)` (RGB images)
     - Initial filters: 8
     - Fully connected layer: 100 neurons
     - Dropout rate: 0.25
     - Output classes: 2 (Tumor, Healthy)

### 2. **Vision Transformer (ViT) Model** (`BrainTumorViT`)
   - Built using **PyTorch**
   - Learns global context and relationships between regions of the image
   - Architecture:
     - Image size: 256×256
     - Patch size: 16×16
     - Embedding dimension: 768
     - Number of transformer layers: 8
     - Number of attention heads: 8
     - MLP ratio: 4.0
     - Dropout: 0.1
     - Stochastic depth rate: 0.1

During prediction, the system allows users to select either model via API parameter.

---

## ⚙️ Tech Stack

| Component | Technology |
|------------|-------------|
| **Backend** | FastAPI |
| **Models** | CNN (PyTorch), ViT (PyTorch) |
| **Language** | Python 3.10+ |
| **Server** | Uvicorn |
| **Image Processing** | PIL, torchvision |
| **Environment** | Virtualenv (`venv`) |
| **Dataset** | Brain MRI (Healthy vs Tumor) |

---

## 📁 Project Structure

```
fastapi-brain-tumor-detection/
│
├── models/
│   ├── cnn_model.py          # CNN architecture definition
│   └── vit_model.py          # Vision Transformer architecture
│
├── weights/
│   ├── weights.pt            # Trained CNN model weights
│   └── brain_tumor_vit_best.pth  # Trained ViT model weights
│
├── main.py                   # FastAPI application
└── requirements.txt          # Python dependencies
```

---

## 🔧 Installation

### Prerequisites
- Python 3.10 or higher
- CUDA-compatible GPU (optional, for faster inference)

### Setup Steps

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd fastapi-brain-tumor-detection
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Update model paths**
   
   Edit `main.py` and update the paths to your model weights:
   ```python
   cnn_model_path = "path/to/your/weights.pt"
   vit_model_path = "path/to/your/brain_tumor_vit_best.pth"
   ```

---

## 🚀 Running the API

Start the FastAPI server:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at: **`http://localhost:8000`**

Interactive API documentation (Swagger UI): **`http://localhost:8000/docs`**

---

## 📡 API Endpoints

### **POST `/predict`**

Uploads an MRI image and returns a tumor detection prediction.

#### **Request Parameters:**
- `file` (file): MRI image file (JPEG, PNG, etc.)
- `model_type` (string): Model to use for prediction
  - Options: `"cnn"` or `"vit"`

#### **Example Request (cURL):**
```bash
curl -X POST "http://localhost:8000/predict" \
  -F "file=@brain_scan.jpg" \
  -F "model_type=cnn"
```

#### **Example Response:**
```json
{
  "model": "CNN",
  "prediction": "Tumor",
  "confidence": 0.9547
}
```

Or for a healthy scan:
```json
{
  "model": "VIT",
  "prediction": "Healthy",
  "confidence": 0.9821
}
```

#### **Error Response:**
```json
{
  "error": "Invalid model_type. Choose 'cnn' or 'vit'."
}
```

---

## 🧪 Image Preprocessing

All uploaded images undergo the following preprocessing pipeline:

1. **Resize** to 256×256 pixels
2. **Convert** to tensor format
3. **Normalize** using ImageNet statistics:
   - Mean: `[0.485, 0.456, 0.406]`
   - Std: `[0.229, 0.224, 0.225]`

---

## 🎯 Model Prediction Logic

The prediction process:

1. User uploads an MRI image
2. Image is preprocessed and converted to tensor
3. Selected model (CNN or ViT) processes the image
4. Softmax activation produces probability distribution
5. Highest probability class is returned with confidence score

**Class Mapping:**
- `0` → Tumor
- `1` → Healthy

---

## 🌐 CORS Configuration

The API is configured with permissive CORS settings to allow cross-origin requests from any domain. This is useful during development but should be restricted in production:

```python
origins = ["*"]  # Change to specific domains in production
```

---

## 🔒 Security Considerations

For production deployment:

1. **Restrict CORS origins** to specific domains
2. **Add authentication** for API access
3. **Implement rate limiting** to prevent abuse
4. **Validate file types** and sizes
5. **Use HTTPS** for encrypted communication

---

## 📊 Model Performance

Both models are trained on brain MRI datasets and provide high accuracy:

- **CNN Model**: Fast inference, good for edge deployment
- **ViT Model**: Better global understanding, higher accuracy on complex cases

Choose the model based on your requirements:
- Use **CNN** for faster predictions and lower computational cost
- Use **ViT** for potentially higher accuracy on challenging cases

---


## 👥 Contributors

[Sandra Georgiev]

---

## 📧 Contact

For questions or support, please contact [sandrageorgiev002@gmail.com]

---

## ⚠️ Disclaimer

This tool is intended for research and educational purposes only. It should not be used as a substitute for professional medical diagnosis. Always consult qualified healthcare professionals for medical advice.
