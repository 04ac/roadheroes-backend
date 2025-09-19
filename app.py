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

try:
    model = YOLO('best.pt')

    if torch.cuda.is_available():
        model.to('cuda')
        logger.info("Model loaded successfully for GPU inference")
    else:
        logger.info("Model loaded successfully for CPU inference")
except Exception as e:
    logger.error(f"Failed to load model: {str(e)}")
    raise

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

if not SUPABASE_URL or not SUPABASE_KEY:
    raise ValueError("Supabase URL or Key is not set in the environment variables")

supabase = create_client(SUPABASE_URL, SUPABASE_KEY)


def decode_image(image_bytes: bytes) -> np.ndarray:
    """Decode image bytes to OpenCV format."""
    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        return img
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image format: {str(e)}")

def calculate_severity(boxes: List[List[float]], img_shape: tuple) -> float:
    """Calculate the severity score for an uploaded image."""
    if not boxes:
        return 0.0
    
    img_height, img_width = img_shape[:2]
    img_area = img_height * img_width
    severity_score = 0
    
    for box in boxes:
        x1, y1, x2, y2 = box
        pothole_area = (x2 - x1) * (y2 - y1)
        size_factor = (pothole_area / img_area) * 100
        
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        distance_from_center = np.sqrt(
            ((center_x - img_width/2) / (img_width/2))**2 +
            ((center_y - img_height/2) / (img_height/2))**2
        )
        position_factor = 1 - (distance_from_center / np.sqrt(2))
        
        severity_score += size_factor * position_factor
    
    num_potholes_factor = min(len(boxes) * 10, 50)
    severity_score += num_potholes_factor

    return int(severity_score)

def draw_boxes(image: np.ndarray, boxes: List[List[float]]) -> np.ndarray:
    """Utility function to draw bounding boxes on an image."""
    img_copy = image.copy()
    for box in boxes:
        x1, y1, x2, y2 = [int(coord) for coord in box]
        cv2.rectangle(img_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
    return img_copy


@app.get("/")
async def root():
    """Health check endpoint."""
    return {"status": "active", "message": "Pothole Detection API is running"}

@app.post("/detect_potholes")
async def detect_potholes(
    file: UploadFile = File(...),
    username: str = Form(...),
    description: str = Form(...),
    date_taken: str = Form(...),
    latitude: float = Form(...),
    longitude: float = Form(...)
):
    """
    Endpoint for pothole detection using YOLO and severity classification.
    Annotated image with bounding boxes saved to Supabase Storage.
    """
    start_time = time.time()
    try:
        # Image decoding
        decode_start = time.time()

        image_bytes = await file.read()
        image = decode_image(image_bytes)

        decode_time = time.time() - decode_start
        logger.info(f"Image decoding took: {decode_time:.3f} seconds")
        logger.info(f"Processing image {description}")


        # Model inference
        inference_start = time.time()

        results = model(image)[0]
        inference_time = time.time() - inference_start

        logger.info(f"Model inference took: {inference_time:.3f} seconds")


        boxes = []
        for box in results.boxes.xyxy:
            boxes.append(box.tolist())
        logger.info(f"Detected {len(boxes)} potholes")

        severity = calculate_severity(boxes, image.shape)
        annotated_image = draw_boxes(image, boxes)

        _, buffer = cv2.imencode('.jpg', annotated_image)


        # Upload to Supabase Storage
        upload_start = time.time()

        file_name = f"annotated_images/{username.replace(' ', '_')}_{date_taken.replace(' ', '_')}.jpg"
        
        response = supabase.storage.from_("roadheroes_images").upload(
            file_name, buffer.tobytes(), {"content-type": "image/jpeg"}
        )

        # Check if the upload was successful
        if not response or hasattr(response, "error"):
            raise HTTPException(status_code=500, detail="Failed to upload image to Supabase Storage")

        image_url = f"{SUPABASE_URL}/storage/v1/object/public/roadheroes_images/{file_name}"

        upload_time = time.time() - upload_start
        logger.info(f"Image upload took: {upload_time:.3f} seconds")


        # Save metadata to Supabase Database
        db_start = time.time()

        data = {
            "username": username,
            "description": description,
            "date_taken": date_taken,
            "latitude": latitude,
            "longitude": longitude,
            "severity": severity,
            "image_url": image_url
        }
        response = supabase.table("pothole_reports").insert(data).execute()
        if not response or hasattr(response, "error"):
            raise HTTPException(status_code=500, detail="Failed to save metadata to Supabase Database")
        
        db_time = time.time() - db_start
        logger.info(f"Database insert took: {db_time:.3f} seconds")

        total_time = time.time() - start_time
        logger.info(f"Total request processing took: {total_time:.3f} seconds")
        logger.info(f"Performance breakdown - Decode: {decode_time:.3f}s, Inference: {inference_time:.3f}s, Upload: {upload_time:.3f}s, DB: {db_time:.3f}s")

        return {
            "message": "Pothole report saved successfully",
            "severity": severity,
            "image_url": image_url,
            "processing_time": {
                "total": round(total_time, 3),
                "decode": round(decode_time, 3),
                "inference": round(inference_time, 3),
                "upload": round(upload_time, 3),
                "database": round(db_time, 3)
            }
        }

    except Exception as e:
        logger.error(f"Error processing request: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    # Use NGROK for testing
    NGROK_URL = os.getenv("NGROK_URL")

    if NGROK_URL:
        logger.info(f"NGROK URL: {NGROK_URL}")
        logger.info(f"API Documentation available at: {NGROK_URL}/docs")
    
    uvicorn.run(app, host="0.0.0.0", port=80)