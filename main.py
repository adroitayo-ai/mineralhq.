
import io
import os
from pathlib import Path

import torch
import torchvision.models as models
import torchvision.transforms as transforms

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError


# ==========================================
# PATH CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "dist"
ASSETS_DIR = FRONTEND_DIR / "assets"

MODEL_PATH = Path(
    os.getenv(
        "MODEL_PATH",
        BASE_DIR / "mineral_Restnet18_v2.pth"
    )
)


# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="MineralHQ API",
    description="AI-powered mineral identification API",
    version="1.0.0"
)

allowed_origins = [
    x.strip()
    for x in os.getenv("ALLOWED_ORIGINS", "").split(",")
    if x.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins or ["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"]
)


# ==========================================
# AI MODEL CONFIGURATION
# ==========================================

model = None
class_names = []
model_error = None


def load_model():
    global model, class_names, model_error

    if not MODEL_PATH.is_file():
        model_error = (
            f"Model file not found at {MODEL_PATH}. "
            "Please provide the trained ResNet18 checkpoint."
        )
        return

    try:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=False
        )

        idx_to_label = checkpoint["idx_to_label"]

        if isinstance(idx_to_label, dict):
            class_names = [
                str(
                    idx_to_label[i]
                    if i in idx_to_label
                    else idx_to_label[str(i)]
                )
                for i in range(len(idx_to_label))
            ]
        else:
            class_names = [
                str(name) for name in idx_to_label
            ]

        # Correct architecture: ResNet18
        network = models.resnet18(weights=None)

        network.fc = torch.nn.Linear(
            network.fc.in_features,
            len(class_names)
        )

        network.load_state_dict(
            checkpoint["model_state_dict"]
        )

        network.eval()

        model = network
        model_error = None

    except Exception as exc:
        model = None
        class_names = []
        model_error = (
            f"Could not load the ResNet18 checkpoint: {exc}"
        )


load_model()


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    ),
])


# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_error": model_error,
        "classes": len(class_names)
    }


@app.get("/api/health")
def api_health():
    return health()


# ==========================================
# MINERAL IDENTIFICATION
# ==========================================

@app.post("/identify")
async def identify(file: UploadFile = File(...)):

    if model is None:
        raise HTTPException(
            status_code=503,
            detail=model_error or
            "The mineral identification model is unavailable."
        )

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload an image file."
        )

    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="The uploaded image is empty."
        )

    if len(image_bytes) > 12 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Image is too large. Maximum size is 12 MB."
        )

    try:
        image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a valid image."
        )

    tensor = transform(image).unsqueeze(0)

    with torch.inference_mode():
        probabilities = torch.softmax(
            model(tensor),
            dim=1
        )[0]

    top = torch.topk(
        probabilities,
        min(3, len(class_names))
    )

    return {
        "results": [
            {
                "name": class_names[index.item()],
                "confidence": round(score.item() * 100, 1)
            }
            for score, index in zip(
                top.values,
                top.indices
            )
        ]
    }


# ==========================================
# FRONTEND ASSETS
# ==========================================

if ASSETS_DIR.is_dir():
    app.mount(
        "/assets",
        StaticFiles(directory=ASSETS_DIR),
        name="assets"
    )


# ==========================================
# FRONTEND ROUTES
# ==========================================

@app.get("/", include_in_schema=False)
def serve_frontend():

    index_file = FRONTEND_DIR / "index.html"

    if index_file.is_file():
        return FileResponse(
            index_file,
            media_type="text/html"
        )

    return {
        "message": "MineralHQ API is running. Frontend dist folder was not found.",
        "api_docs": "/docs",
        "health": "/health"
    }


@app.get("/{file_path:path}", include_in_schema=False)
def frontend_files(file_path: str):

    requested = (
        FRONTEND_DIR / file_path
    ).resolve()

    if (
        FRONTEND_DIR.resolve() in requested.parents
        and requested.is_file()
    ):
        return FileResponse(requested)

    index_file = FRONTEND_DIR / "index.html"

    if index_file.is_file():
        return FileResponse(
            index_file,
            media_type="text/html"
        )

    raise HTTPException(
        status_code=404,
        detail="Not found"
    )

