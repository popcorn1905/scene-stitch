from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel
from ultralytics import YOLO
import shutil
import os

app = FastAPI()

# CORS setup to allow React frontend to communicate
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # in prod, restrict to your domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load models only once
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
yolo_model = YOLO("yolov8n.pt")
labels = ["white shirt", "black jeans", "leather jacket", "formal suit", "hoodie", "sneakers", "kurta", "saree", "t-shirt", "cargo pants"]

@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
    contents = await file.read()
    with open("temp.jpg", "wb") as f:
        f.write(contents)

    results = yolo_model("temp.jpg")
    names = yolo_model.names
    img = Image.open("temp.jpg").convert("RGB")

    # Take center crop as demo (real code: loop through detected boxes)
    width, height = img.size
    crop = img.crop((width * 0.25, height * 0.25, width * 0.75, height * 0.75))

    # Process with CLIP
    inputs = processor(images=crop, return_tensors="pt")
    image_features = clip_model.get_image_features(**inputs)
    text_inputs = processor(text=labels, return_tensors="pt", padding=True)
    text_features = clip_model.get_text_features(**text_inputs)

    similarity = torch.nn.functional.cosine_similarity(image_features, text_features)
    best_match_idx = similarity.argmax().item()
    matched_label = labels[best_match_idx]

    os.remove("temp.jpg")
    return {"suggestions": matched_label}
