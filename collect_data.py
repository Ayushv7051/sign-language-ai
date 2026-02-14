import cv2
import mediapipe as mp
import csv
import os

# --- Configuration ---
FILE_NAME = "hand_data.csv"

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)

# Initialize CSV file if it doesn't exist
if not os.path.exists(FILE_NAME):
    with open(FILE_NAME, mode='w', newline='') as f:
        writer = csv.writer(f)
        # Create headers: label, x0, y0, x1, y1 ... x20, y20
        headers = ["label"]
        for i in range(21):
            headers.extend([f"x{i}", f"y{i}"])
        writer.writerow(headers)

cap = cv2.VideoCapture(0)

print("--- DATA COLLECTOR ---")
print("1. Make a hand sign.")
print("2. Press a letter key (a-z) to save that sign.")
print("   Example: Hold 'A' sign, press 'a' multiple times.")
print("3. Press 'q' to quit.")

while True:
    success, image = cap.read()
    if not success: continue

    image = cv2.flip(image, 1)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)

    # Draw landmarks
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Data Collector", image)
    
    # Key controls
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    
    # If user presses a letter (a-z), save the data
    if 97 <= key <= 122 and results.multi_hand_landmarks:
        letter = chr(key).upper() # Convert 'a' to 'A'
        
        # Get the first hand detected
        hand_landmarks = results.multi_hand_landmarks[0]
        
        # Normalize data: Store coordinates relative to the Wrist (point 0)
        # This makes the detection work even if your hand moves around the screen.
        base_x = hand_landmarks.landmark[0].x
        base_y = hand_landmarks.landmark[0].y
        
        row = [letter]
        for lm in hand_landmarks.landmark:
            # Save relative coordinates (x - wrist_x, y - wrist_y)
            row.extend([lm.x - base_x, lm.y - base_y])
            
        with open(FILE_NAME, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(row)
            
        print(f"Saved sample for letter: {letter}")

cap.release()
cv2.destroyAllWindows()