import torch
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse
from PIL import Image
import torch.nn.functional as F
from starlette.middleware.cors import CORSMiddleware
from torchvision import transforms

from models.cnn_model import CNN_TUMOR
from models.vit_model import BrainTumorViT

app = FastAPI(title="Brain Tumor Detection API")

origins = ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


cnn_model_path = "/Users/sandrageorgiev/Desktop/fastapi-brain-tumor-detection/weights/weights.pt"
vit_model_path_2 = "/Users/sandrageorgiev/Desktop/fastapi-brain-tumor-detection/weights/brain_tumor_vit_best.pth"


CNN_params_model={
        "shape_in": (3,256,256),
        "initial_filters": 8,
        "num_fc1": 100,
        "dropout_rate": 0.25,
        "num_classes": 2
}

cnn_model = CNN_TUMOR(CNN_params_model)
cnn_model.load_state_dict(torch.load(cnn_model_path, map_location=device, weights_only=True))
cnn_model.to(device)
cnn_model.eval()


vit_params_model = {
    "img_size": 256,        # IMAGE_SIZE
    "patch_size": 16,       # PATCH_SIZE
    "in_chans": 3,          # IN_CHANNELS
    "embed_dim": 768,       # EMBED_DIM
    "depth": 8,             # NUM_LAYERS
    "num_heads": 8,         # NUM_HEADS
    "mlp_ratio": 4.0,       # MLP_DIM / EMBED_DIM
    "num_classes": 2,       # NUM_CLASSES
    "dropout": 0.1,         # dropout rate
    "drop_path_rate": 0.1   # stochastic depth
}


vit_model = BrainTumorViT(**vit_params_model)
checkpoint = torch.load(vit_model_path_2, map_location=device)
vit_model.load_state_dict(checkpoint['model_state_dict'])
vit_model.to(device)
vit_model.eval()


# Preprocessing
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

class_mapping = {1: "Healthy", 0: "Tumor"}


def predict(model, image: Image.Image):
    image_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(image_tensor)
        probs = F.softmax(outputs, dim=1)
        conf, pred = torch.max(probs, 1)
    return class_mapping[int(pred.item())], float(conf.item())


# API endpoint
@app.post("/predict")
async def predict_image(
    file: UploadFile = File(...),
    model_type: str = Form(..., description="Choose model: 'cnn' or 'vit'")
):
    try:
        image = Image.open(file.file).convert("RGB")

        if model_type.lower() == "cnn":
            pred, conf = predict(cnn_model, image)
        elif model_type.lower() == "vit":
            pred, conf = predict(vit_model, image)
        else:
            return JSONResponse(
                content={"error": "Invalid model_type. Choose 'cnn' or 'vit'."},
                status_code=400
            )

        return {
            "model": model_type.upper(),
            "prediction": pred,
            "confidence": round(conf, 4)
        }

    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=400)
