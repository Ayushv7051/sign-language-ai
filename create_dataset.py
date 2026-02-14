import os
import pickle
import mediapipe as mp
import cv2
import matplotlib.pyplot as plt

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)

DATA_DIR = './dataset'

data = []
labels = []

# Check if dataset exists
if not os.path.exists(DATA_DIR):
    print(f"Error: Directory '{DATA_DIR}' not found. Please make sure your images are in a folder named 'dataset'.")
    exit()

print("Scanning images... this may take a while.")

for dir_ in os.listdir(DATA_DIR):
    # Skip hidden files (like .DS_Store)
    if dir_.startswith('.'): continue
    
    path = os.path.join(DATA_DIR, dir_)
    if not os.path.isdir(path): continue

    print(f"Processing Class: {dir_}")
    
    for img_path in os.listdir(path):
        data_aux = []
        x_ = []
        y_ = []

        try:
            img = cv2.imread(os.path.join(path, img_path))
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            results = hands.process(img_rgb)
            
            # If a hand is detected
            if results.multi_hand_landmarks:
                # ONLY use the first hand detected (Index 0)
                hand_landmarks = results.multi_hand_landmarks[0]
                
                # Get all X, Y coordinates
                for i in range(len(hand_landmarks.landmark)):
                    x = hand_landmarks.landmark[i].x
                    y = hand_landmarks.landmark[i].y
                    x_.append(x)
                    y_.append(y)

                # Normalize (make relative to the hand position, not the screen)
                for i in range(len(hand_landmarks.landmark)):
                    x = hand_landmarks.landmark[i].x
                    y = hand_landmarks.landmark[i].y
                    data_aux.append(x - min(x_))
                    data_aux.append(y - min(y_))

                data.append(data_aux)
                labels.append(dir_)
                
        except Exception as e:
            pass # Skip bad images

f = open('data.pickle', 'wb')
pickle.dump({'data': data, 'labels': labels}, f)
f.close()
print("\nDone! Created 'data.pickle'. Now run 'train_classifier.py'.")