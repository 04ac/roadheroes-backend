import requests
from datetime import datetime
from dotenv import load_dotenv
import os

load_dotenv()

# Use NGROK URL for testing
url = f"{os.getenv("NGROK_URL")}/detect_potholes"

image_path = "test/test_assets/sample2.png"

# Prepare the payload
with open(image_path, "rb") as image_file:
    files = {"file": ("sample.png", image_file, "image/png")}
    date_taken = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    data = {
        "username": "John Doe",
        "description": "Pothole near the main road",
        "date_taken": date_taken,
        "latitude": 37.7749,
        "longitude": -122.4194
    }

    # Send the POST request
    response = requests.post(url, files=files, data=data)

# Check the response
if response.status_code == 200:
    response_data = response.json()
    print("Response:", response_data)
    
    # Get Supabase Storage URL from response
    print("Annotated image URL:", response_data.get("image_url"))
else:
    print("Error:", response.status_code, response.text)