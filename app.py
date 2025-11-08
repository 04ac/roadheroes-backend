from fastapi import FastAPI, HTTPException, File, UploadFile, Form
import numpy as np
import cv2
from ultralytics import YOLO
from typing import List
import uvicorn
import nest_asyncio
import logging
from supabase import create_client
from dotenv import load_dotenv
import os
import torch
import time

nest_asyncio.apply()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Pothole Detection API")

# ---------------------------
# Load Model
# ---------------------------
try:
    model = YOLO("best.pt")

    if torch.cuda.is_available():
        model.to("cuda")
        logger.info("Model loaded successfully for GPU inference")
    else:
        logger.info("Model loaded successfully for CPU inference")
except Exception as e:
    logger.error(f"Failed to load YOLO model: {e}")
    raise

# ---------------------------
# Supabase Initialization
# ---------------------------
load_dotenv()
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

if not SUPABASE_URL or not SUPABASE_KEY:
    raise ValueError("Supabase URL or Key not set in environment variables")

supabase = create_client(SUPABASE_URL, SUPABASE_KEY)


# ---------------------------
# Helper Functions
# ---------------------------
def decode_image(image_bytes: bytes) -> np.ndarray:
    """Decode image bytes to OpenCV format."""
    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        return cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image format: {str(e)}")


def calculate_severity(boxes: List[List[float]], img_shape: tuple) -> float:
    """Compute severity score based on size and location of potholes."""
    if not boxes:
        return 0.0

    img_height, img_width = img_shape[:2]
    img_area = img_height * img_width
    severity_score = 0.0

    for box in boxes:
        x1, y1, x2, y2 = box
        pothole_area = (x2 - x1) * (y2 - y1)
        size_factor = (pothole_area / img_area) * 100

        # distance from center
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        dist = np.sqrt(((cx - img_width / 2) / (img_width / 2)) ** 2 + ((cy - img_height / 2) / (img_height / 2)) ** 2)
        pos_factor = 1 - (dist / np.sqrt(2))
        severity_score += size_factor * pos_factor

    severity_score += min(len(boxes) * 10, 50)
    return float(min(round(severity_score, 2), 100))


def classify_severity(score: float) -> str:
    """Convert numeric severity into categorical label."""
    if score >= 65:
        return "HIGH"
    elif score >= 40:
        return "MEDIUM"
    else:
        return "LOW"


def draw_boxes(image: np.ndarray, boxes: List[List[float]]) -> np.ndarray:
    """Draw bounding boxes on the image."""
    img_copy = image.copy()
    for box in boxes:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(img_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
    return img_copy


# ---------------------------
# Routes
# ---------------------------
@app.get("/")
async def root():
    return {"status": "active", "message": "Pothole Detection API running"}


@app.post("/detect_potholes")
async def detect_potholes(
    file: UploadFile = File(...),
    user_id: str = Form(...),
    description: str = Form(...),
    date_taken: str = Form(...),
    latitude: float = Form(...),
    longitude: float = Form(...)
):
    """Detect potholes, upload annotated image, and insert ticket + metadata."""
    start_time = time.time()
    try:
        # Decode image
        img_bytes = await file.read()
        image = decode_image(img_bytes)

        # Run YOLO inference
        results = model(image)[0]
        boxes = [box.tolist() for box in results.boxes.xyxy]

        severity_score = calculate_severity(boxes, image.shape)
        severity_label = classify_severity(severity_score)
        annotated_image = draw_boxes(image, boxes)
        _, buffer = cv2.imencode(".jpg", annotated_image)

        # Upload to Supabase Storage
        file_name = f"annotated_images/{user_id}_{date_taken.replace(' ', '_')}.jpg"
        storage_res = supabase.storage.from_("roadheroes_images").upload(
            file_name, buffer.tobytes(), {"content-type": "image/jpeg", "upsert": "true"}
        )
        if hasattr(storage_res, "error"):
            raise HTTPException(status_code=500, detail="Image upload failed")

        image_url = f"{SUPABASE_URL}/storage/v1/object/public/roadheroes_images/{file_name}"

        # Insert pothole metadata
        pothole_data = {
            "latitude": latitude,
            "longitude": longitude,
            "severity": severity_label,
            "image_url": image_url,
            "severity_score": severity_score,
            "description": description,
            "detected_at": date_taken,
        }

        pothole_res = supabase.table("pothole_metadata").insert(pothole_data).execute()
        if hasattr(pothole_res, "error") or not pothole_res.data:
            raise HTTPException(status_code=500, detail="Failed to insert pothole metadata")

        pothole_id = pothole_res.data[0]["id"]

        # Insert ticket referencing pothole + user
        ticket_data = {
            "user_id": user_id,
            "pothole_id": pothole_id,
            "status": "ACTIVE",
        }
        ticket_res = supabase.table("tickets").insert(ticket_data).execute()
        if hasattr(ticket_res, "error"):
            raise HTTPException(status_code=500, detail="Failed to create ticket entry")

        total_time = round(time.time() - start_time, 3)
        logger.info(f"Processed successfully in {total_time}s")

        return {
            "message": "Pothole detected and saved successfully",
            "severity_score": severity_score,
            "severity_label": severity_label,
            "image_url": image_url,
            "pothole_id": pothole_id,
            "ticket_id": ticket_res.data[0]["id"],
            "processing_time": total_time,
        }

    except Exception as e:
        logger.error(f"Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=80)
