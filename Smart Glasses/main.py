from fastapi import FastAPI, UploadFile, File
from ultralytics import YOLO
from transformers import pipeline
import cv2
import numpy as np
from PIL import Image
import io

app = FastAPI()

# Load models globally at startup to prevent overhead on every request
print("Loading YOLOv8 Nano...")
yolo_model = YOLO("yolo11s.pt")

print("Loading Depth Anything V2...")
depth_estimator = pipeline(task="depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf")

# Global calibration settings
CALIBRATION_CONSTANT = 150
DANGER_THRESHOLD_METERS = 2.0 

@app.post("/predict")
async def predict_frame(file: UploadFile = File(...)):
    contents = await file.read()
    pil_image = Image.open(io.BytesIO(contents)).convert("RGB")
    cv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    
    # Generate depth map
    depth_output = depth_estimator(pil_image)
    depth_map = np.array(depth_output["depth"])
    image_width = depth_map.shape[1]
    
    # Run object detection
    results = yolo_model(cv_image, conf=0.4, imgsz=840)
    
    closest_distance = float('inf')
    closest_object_name = ""
    closest_direction = ""
    
    # Map bounding boxes to the depth map to calculate distance per object
    for r in results:
        for box in r.boxes:
            class_id = int(box.cls[0])
            english_name = yolo_model.names[class_id]
            
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(depth_map.shape[1], x2), min(depth_map.shape[0], y2)
            
            # Determine horizontal position for spatial audio feedback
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
            
            # print(f"DEBUG: Found {english_name} {direction} at {estimated_meters:.2f}m")
            
            if estimated_meters < closest_distance:
                closest_distance = estimated_meters
                closest_object_name = english_name
                closest_direction = direction

    # Fallback: Central depth check
    # Acts as an "invisible bumper" for unlabelled obstacles (walls, glass, etc.) that YOLO misses
    if closest_distance > DANGER_THRESHOLD_METERS:
        height, width = depth_map.shape
        
        # Sample the center 40% of the user's field of view
        y1, y2 = int(height * 0.3), int(height * 0.7) 
        x1, x2 = int(width * 0.3), int(width * 0.7)   
        
        center_region = depth_map[y1:y2, x1:x2]
        
        median_center_depth = np.median(center_region)
        if median_center_depth == 0: 
            median_center_depth = 0.001
            
        center_meters = CALIBRATION_CONSTANT / median_center_depth
        
        if center_meters <= DANGER_THRESHOLD_METERS:
            # print(f"DEBUG: YOLO missed it, but depth map found an obstacle at {center_meters:.2f}m")
            closest_distance = center_meters
            closest_object_name = "large obstacle"
            closest_direction = "dead ahead"

    # Construct response payload
    if closest_distance != float('inf'):
        # Cast to standard Python types to prevent FastAPI serialization errors
        dist_rounded = float(round(closest_distance, 1))
        is_danger = bool(closest_distance <= DANGER_THRESHOLD_METERS)
        
        if is_danger:
            status = "danger"
            warning_msg = f"Warning! {closest_object_name} {closest_direction} is {dist_rounded} meters away."
        else:
            status = "info" 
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