from fastapi import FastAPI, UploadFile, File
from ultralytics import YOLO
from transformers import pipeline
import cv2
import numpy as np
from PIL import Image
import io

app = FastAPI()

# ==========================================
# 1. LOAD AI MODELS
# ==========================================
print("Loading YOLOv8 Nano...")
yolo_model = YOLO("yolo11s.pt")
print("Loading Depth Anything V2...")
depth_estimator = pipeline(task="depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf")

# ==========================================
# 2. CONFIGURATION & CALIBRATION
# ==========================================
CALIBRATION_CONSTANT = 150
DANGER_THRESHOLD_METERS = 2.0 # Set back to a normal 2 meters!

@app.post("/predict")
async def predict_frame(file: UploadFile = File(...)):
    contents = await file.read()
    pil_image = Image.open(io.BytesIO(contents)).convert("RGB")
    cv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    
    depth_output = depth_estimator(pil_image)
    depth_map = np.array(depth_output["depth"])
    image_width = depth_map.shape[1]
    
    # --- STEP 3: RUN OBJECT DETECTION ---
    # conf=0.6 means "Only tell me if you are 60% sure or higher"
    results = yolo_model(cv_image, conf=0.4, imgsz=840)
    
    closest_distance = float('inf')
    closest_object_name = ""
    closest_direction = ""
    
    # --- STEP 4: COMBINE DATA ---
    for r in results:
        for box in r.boxes:
            class_id = int(box.cls[0])
            english_name = yolo_model.names[class_id]
            
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(depth_map.shape[1], x2), min(depth_map.shape[0], y2)
            
            center_x = (x1 + x2) / 2
            if center_x < (image_width / 3):
                direction = "on your left"
            elif center_x < (image_width / 3) * 2:
                direction = "dead ahead"
            else:
                direction = "on your right"
            
            object_depth_area = depth_map[y1:y2, x1:x2]
            if object_depth_area.size == 0:
                continue
            
            median_depth_value = np.median(object_depth_area)
            if median_depth_value == 0:
                median_depth_value = 0.001 
                
            estimated_meters = CALIBRATION_CONSTANT / median_depth_value
            
            # Print to terminal so YOU can see what is happening!
            print(f"DEBUG: Found {english_name} {direction} at {estimated_meters:.2f}m")
            
            if estimated_meters < closest_distance:
                closest_distance = estimated_meters
                closest_object_name = english_name
                closest_direction = direction
# ... (Your existing YOLO loop finishes here) ...

    # ==========================================
    # --- STEP 4.5: THE "INVISIBLE BUMPER" FALLBACK ---
    # If YOLO didn't find any dangerous objects, check the pure depth map!
    # ==========================================
    if closest_distance > DANGER_THRESHOLD_METERS:
        # 1. Grab a square box right in the center of the screen (where the user is walking)
        height, width = depth_map.shape
        y1, y2 = int(height * 0.3), int(height * 0.7) # Middle 40% of height
        x1, x2 = int(width * 0.3), int(width * 0.7)   # Middle 40% of width
        
        center_region = depth_map[y1:y2, x1:x2]
        
        # 2. Calculate the depth of whatever is in front of the camera
        median_center_depth = np.median(center_region)
        if median_center_depth == 0: 
            median_center_depth = 0.001
            
        center_meters = CALIBRATION_CONSTANT / median_center_depth
        
        # 3. If there is a wall/door close by, override YOLO!
        if center_meters <= DANGER_THRESHOLD_METERS:
            print(f"DEBUG: YOLO missed it, but Depth Map found an obstacle at {center_meters:.2f}m!")
            closest_distance = center_meters
            closest_object_name = "large obstacle"
            closest_direction = "dead ahead"

    # --- STEP 5: NEW EXPLORE MODE LOGIC ---
    # ... (Keep your existing Step 5 code here) ...
    # --- STEP 5: NEW EXPLORE MODE LOGIC ---
    if closest_distance != float('inf'):
  # Force it to be a standard Python float
        dist_rounded = float(round(closest_distance, 1))
        
        # Force it to be a standard Python boolean
        is_danger = bool(closest_distance <= DANGER_THRESHOLD_METERS)
        
        if is_danger:
            status = "danger"
            warning_msg = f"Warning! {closest_object_name} {closest_direction} is {dist_rounded} meters away."
        else:
            status = "info" # It is safe, but we still tell the phone about it
            warning_msg = f"I see a {closest_object_name} {closest_direction} at {dist_rounded} meters."

        return {
            "status": status,
            "is_danger": is_danger,
            "object": closest_object_name,
            "direction": closest_direction,
            "distance_meters": dist_rounded,
            "message": warning_msg
        }
        
    return {
        "status": "clear",
        "is_danger": False,
        "object": "none",
        "direction": "none",
        "distance_meters": 99.9,
        "message": "Path is clear."
    }
#uvicorn main:app --host 0.0.0.0 --port 5000 --reload