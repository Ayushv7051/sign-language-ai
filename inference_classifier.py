import pickle
import cv2
import mediapipe as mp
import numpy as np

# 1. Load the trained model
model_load = pickle.load(open('./model.p', 'rb'))

try:
    model = model_load['model']
except (TypeError, KeyError):
    model = model_load

# 2. Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.3)

# 3. Initialize Webcam
cap = cv2.VideoCapture(0)

while True:
    data_aux = []
    x_ = []
    y_ = []

    ret, frame = cap.read()
    if not ret:
        break

    H, W, _ = frame.shape
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(frame_rgb)
    
    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]

        # Draw landmarks (Pink color for connections)
        mp_drawing.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS,
            mp_drawing_styles.get_default_hand_landmarks_style(),
            mp_drawing_styles.get_default_hand_connections_style())

        for i in range(len(hand_landmarks.landmark)):
            x = hand_landmarks.landmark[i].x
            y = hand_landmarks.landmark[i].y
            x_.append(x)
            y_.append(y)

        for i in range(len(hand_landmarks.landmark)):
            x = hand_landmarks.landmark[i].x
            y = hand_landmarks.landmark[i].y
            data_aux.append(x - min(x_))
            data_aux.append(y - min(y_))

        # Prediction
        try:
            # Get the Class (Letter) and the Confidence (Probability)
            prediction = model.predict([np.asarray(data_aux)])
            probabilities = model.predict_proba([np.asarray(data_aux)])
            confidence = max(probabilities[0])
            
            predicted_character = str(prediction[0])

            # Calculate box coordinates
            x1 = int(min(x_) * W) - 10
            y1 = int(min(y_) * H) - 10
            x2 = int(max(x_) * W) - 10
            y2 = int(max(y_) * H) - 10

            # --- VISUAL STYLING ---
            # Only show if confidence is reasonable (> 20%)
            if confidence > 0.2:
                # 1. Draw a colorful bounding box (Neon Green)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 4)
                
                # 2. Draw a filled background box for the text (Black)
                cv2.rectangle(frame, (x1, y1 - 60), (x2, y1), (0, 0, 0), -1)

                # 3. Create the text: "A  (95%)"
                display_text = f"{predicted_character} {round(confidence * 100)}%"

                # 4. Write the text in White
                cv2.putText(frame, display_text, (x1 + 5, y1 - 15), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
            
            print(f"Detected: {predicted_character} ({round(confidence * 100)}%)")

        except Exception as e:
            pass

    cv2.imshow('frame', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()