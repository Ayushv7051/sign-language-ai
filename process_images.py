import os
import cv2
import mediapipe as mp
import csv

# --- Configuration ---
DATA_DIR = './dataset'       
FILE_NAME = 'hand_data.csv' 

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
# Set max_num_hands=2 to support ISL (Double handed signs)
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=2, min_detection_confidence=0.5)

# 1. Setup CSV File
print(f"Creating {FILE_NAME}...")
with open(FILE_NAME, mode='w', newline='') as f:
    writer = csv.writer(f)
    headers = ["label"]
    # We define 84 columns (21 landmarks * 2 (x,y) * 2 hands)
    for i in range(84):
        headers.append(f"val_{i}")
    writer.writerow(headers)

# 2. Check Directory
if not os.path.exists(DATA_DIR):
    print(f"Error: Directory '{DATA_DIR}' not found. Please create it and add your image folders (A, B, 1, 2, etc.).")
    exit()

# 3. Process Images
print(f"Scanning '{DATA_DIR}' for images...")

# Loop through each folder (A, B, C...)
for label in os.listdir(DATA_DIR):
    class_path = os.path.join(DATA_DIR, label)
    
    # Skip if it's not a folder (e.g. .DS_Store files)
    if not os.path.isdir(class_path):
        continue

    print(f"Processing Class: {label}")
    
    # Loop through images in that folder
    for img_name in os.listdir(class_path):
        # Filter for valid image types
        if not (img_name.lower().endswith('.jpg') or img_name.lower().endswith('.jpeg') or img_name.lower().endswith('.png')):
            continue

        img_path = os.path.join(class_path, img_name)
        
        # Read Image
        image = cv2.imread(img_path)
        if image is None:
            print(f"  Warning: Could not read {img_name}, skipping.")
            continue

        # Process with MediaPipe
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = hands.process(image_rgb)

        if results.multi_hand_landmarks:
            data_aux = []
            
            # Loop through detected hands (1 or 2)
            for hand_landmarks in results.multi_hand_landmarks:
                # Normalize coordinates relative to the wrist (landmark 0)
                base_x = hand_landmarks.landmark[0].x
                base_y = hand_landmarks.landmark[0].y
                
                for lm in hand_landmarks.landmark:
                    data_aux.append(lm.x - base_x)
                    data_aux.append(lm.y - base_y)

            # --- PADDING LOGIC ---
            # Fixed size input: 84 elements
            expected_length = 84
            current_length = len(data_aux)
            
            # If only 1 hand detected (42 elements), pad with zeros to match the expected 84
            if current_length < expected_length:
                data_aux.extend([0.0] * (expected_length - current_length))
            
            # If more than 2 hands (rare noise), trim it
            data_aux = data_aux[:expected_length]

            # Write to CSV
            row = [label] + data_aux
            with open(FILE_NAME, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(row)

print("Processing complete! You can now run 'train_model.py'.")