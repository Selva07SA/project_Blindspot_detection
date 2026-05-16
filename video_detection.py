import cv2
from ultralytics import YOLO
import time
import numpy as np
import os

print("Initialising NeuroSpot Video Processor...")

# Load a pre-trained YOLOv8 model
model = YOLO('yolov8n.pt')
print("YOLOv8 model loaded successfully.")

# Video source: use local file
video_source = "danger.mp4"
cap = cv2.VideoCapture(video_source)

if not cap.isOpened():
    print(f"Error: Could not open video source: {video_source}.")
    video_source = "danger.mp4"
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print("Error: No video files found.")
        exit()

print(f"Successfully opened video source: {video_source}")
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
print(f"Video properties: Width={frame_width}, Height={frame_height}, FPS={fps}")

# Define colors
GREEN = (0, 255, 0)
ORANGE = (0, 165, 255)
RED = (0, 0, 255)

# Setup Output Folders
base_output = os.path.join("output", "video")
dirs = {
    "DANGER!": os.path.join(base_output, "danger"),
    "WARNING!": os.path.join(base_output, "warning"),
    "Safe": os.path.join(base_output, "safe")
}
for d in dirs.values():
    os.makedirs(d, exist_ok=True)

# --- Define static blind spot zones ---
red_zone_left = (0, int(frame_height * 0.7), int(frame_width * 0.25), frame_height)
red_zone_right = (int(frame_width * 0.75), int(frame_height * 0.7), frame_width, frame_height)
orange_zone_left = (0, int(frame_height * 0.5), int(frame_width * 0.35), int(frame_height * 0.7))
orange_zone_right = (int(frame_width * 0.65), int(frame_height * 0.5), frame_width, int(frame_height * 0.7))

def is_in_zone(point, zone):
    px, py = point
    x1, y1, x2, y2 = zone
    return x1 <= px <= x2 and y1 <= py <= y2

target_classes = [0, 1, 2, 3, 5, 7] # person, bicycle, car, motorcycle, bus, truck
min_confidence = 0.2
frame_count = 0
frame_limit = int(fps * 30) if fps > 0 else 750

while cap.isOpened() and frame_count < frame_limit:
    success, frame = cap.read()
    if not success:
        break

    annotated_frame = frame.copy()
    
    results = model(frame, verbose=False)
    detections = results[0].boxes.data

    # Side Statuses
    left_status = {"level": "Safe", "color": GREEN, "dist": float('inf')}
    right_status = {"level": "Safe", "color": GREEN, "dist": float('inf')}
    
    object_detected = False

    for *xyxy, conf, cls in detections:
        if int(cls) not in target_classes or conf < min_confidence:
            continue
        
        object_detected = True
        x1, y1, x2, y2 = map(int, xyxy)
        # Use BOTTOM CENTER for more accurate ground-plane zone detection
        ground_x, ground_y = (x1 + x2) // 2, y2
        
        # Distance Calculation
        avg_heights = {0: 1.7, 1: 0.8, 2: 1.5, 3: 1.1, 5: 3.0, 7: 3.5}
        known_height = avg_heights.get(int(cls), 1.5)
        focal_length = 700 
        pixel_height = max(y2 - y1, 1)
        distance = (known_height * focal_length) / pixel_height

        # Proximity Logic
        bbox_area = (x2 - x1) * (y2 - y1)
        size_ratio = bbox_area / (frame_width * frame_height)
        is_large = size_ratio > 0.15

        # --- Strict Distance-Based Filtering ---
        # Side Lane Detection (Left half and Right half)
        is_on_left = x1 < int(frame_width * 0.50)
        is_on_right = x2 > int(frame_width * 0.50)
        
        obj_color = GREEN
        obj_level = "Safe"

        # --- Collision Threat Logic (Strict Distance) ---
        if is_on_left:
            if distance < 2.5:
                obj_level, obj_color = "DANGER", RED
                left_status["level"], left_status["color"] = "DANGER", RED
                left_status["dist"] = min(left_status["dist"], distance)
            elif distance < 3.0:
                if left_status["level"] != "DANGER":
                    obj_level, obj_color = "WARNING", ORANGE
                    left_status["level"], left_status["color"] = "WARNING", ORANGE
                    left_status["dist"] = min(left_status["dist"], distance)

        if is_on_right:
            if distance < 2.5:
                obj_level, obj_color = "DANGER", RED
                right_status["level"], right_status["color"] = "DANGER", RED
                right_status["dist"] = min(right_status["dist"], distance)
            elif distance < 3.0:
                if right_status["level"] != "DANGER":
                    obj_level, obj_color = "WARNING", ORANGE
                    right_status["level"], right_status["color"] = "WARNING", ORANGE
                    right_status["dist"] = min(right_status["dist"], distance)

        # Draw Object Info
        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), obj_color, 2)
        label = f"{model.names[int(cls)]} {distance:.1f}m"
        cv2.putText(annotated_frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, obj_color, 2)

    # --- Side Indicators (Safety UI) ---
    indicator_w = 15
    # Left Bar
    cv2.rectangle(annotated_frame, (0, 0), (indicator_w, frame_height), left_status["color"], -1)
    # Right Bar
    cv2.rectangle(annotated_frame, (frame_width - indicator_w, 0), (frame_width, frame_height), right_status["color"], -1)
    
    # Status Text
    cv2.putText(annotated_frame, f"LEFT: {left_status['level']}", (25, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, left_status["color"], 2)
    cv2.putText(annotated_frame, f"RIGHT: {right_status['level']}", (frame_width - 180, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, right_status["color"], 2)

    # Global Alert Text (Middle Top)
    global_alert = "ALL CLEAR"
    global_color = GREEN
    if left_status["level"] == "DANGER" or right_status["level"] == "DANGER":
        global_alert, global_color = "!!! DANGER !!!", RED
    elif left_status["level"] == "WARNING" or right_status["level"] == "WARNING":
        global_alert, global_color = "WARNING", ORANGE
    
    cv2.putText(annotated_frame, global_alert, (frame_width//2 - 70, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, global_color, 3)

    if object_detected:
        final_alert = "Safe"
        if "DANGER" in [left_status["level"], right_status["level"]]: final_alert = "DANGER!"
        elif "WARNING" in [left_status["level"], right_status["level"]]: final_alert = "WARNING!"
        
        min_dist = min(left_status["dist"], right_status["dist"])
        save_path = os.path.join(dirs[final_alert], f"frame_{frame_count:05d}_dist_{min_dist:.1f}m.jpg")
        cv2.imwrite(save_path, annotated_frame)

    cv2.imshow("NeuroSpot Video Detection", annotated_frame)
    frame_count += 1
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Video processing complete.")
