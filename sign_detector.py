import cv2
import mediapipe as mp
import math

# --- Configuration ---
# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Set up the Hands model
# static_image_mode=False: Optimizes for video stream
# max_num_hands=2: Detects up to 2 hands
# min_detection_confidence=0.5: Threshold for initial detection
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Initialize Camera
cap = cv2.VideoCapture(0)

def detect_gesture(landmarks):
    """
    A simple rule-based classifier to detect basic gestures based on finger positions.
    Args:
        landmarks: List of 21 hand landmarks from MediaPipe.
    Returns:
        String describing the detected gesture.
    """
    
    # Finger tip IDs: Thumb=4, Index=8, Middle=12, Ring=16, Pinky=20
    # Finger base (PIP) IDs: Thumb=2, Index=6, Middle=10, Ring=14, Pinky=18
    
    fingers = []

    # 1. Thumb Detection
    # Check if thumb tip (4) is to the right/left of the IP joint (3)
    # Logic depends on which hand it is, but for simplicity, we check X-distance
    if landmarks[4].x > landmarks[3].x: # Right hand logic (adjust for mirroring)
        fingers.append(1)
    else:
        fingers.append(0)

    # 2. Four Fingers Detection (Index, Middle, Ring, Pinky)
    # Check if tip is above the PIP joint (y-coordinate is smaller when higher in screen)
    finger_tips = [8, 12, 16, 20]
    finger_pips = [6, 10, 14, 18]

    for tip, pip in zip(finger_tips, finger_pips):
        if landmarks[tip].y < landmarks[pip].y:
            fingers.append(1) # Finger is Open
        else:
            fingers.append(0) # Finger is Closed

    # --- Gesture Logic ---
    # fingers list format: [Thumb, Index, Middle, Ring, Pinky]
    # 1 = Open, 0 = Closed
    
    total_fingers = fingers.count(1)
    
    # Note: The thumb logic above is simplistic and might flip based on hand side.
    # We focus on the 4 main fingers for robust "counting".
    
    main_fingers = fingers[1:] # Index to Pinky
    
    if main_fingers == [0, 0, 0, 0]:
        # All main fingers closed
        if fingers[0] == 1 or fingers[0] == 0: # Thumb can be in or out
            return "Fist / Rock"
            
    if main_fingers == [1, 1, 1, 1]:
        return "Open Hand / Paper"
        
    if main_fingers == [1, 1, 0, 0]:
        return "Peace / Victory"
        
    if main_fingers == [1, 0, 0, 0] or main_fingers == [0, 0, 0, 0]:
         # Check specifically for Thumbs Up (Tip is significantly above other fingers)
         # And thumb tip (4) is above Index Base (5)
         if landmarks[4].y < landmarks[5].y and landmarks[4].y < landmarks[17].y:
             return "Thumbs Up"
    
    if main_fingers == [1, 0, 0, 1]:
        return "Rock n Roll"

    return "Unknown"

print("Starting Camera... Press 'q' to exit.")

while cap.isOpened():
    success, image = cap.read()
    if not success:
        print("Ignoring empty camera frame.")
        continue

    # Flip the image horizontally for a later selfie-view display
    # and convert the BGR image to RGB.
    image = cv2.flip(image, 1)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Process the image and detect hands
    results = hands.process(image_rgb)

    # Draw the hand annotations on the image.
    # Convert back to BGR for OpenCV rendering
    image = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            
            # 1. Draw the skeleton
            mp_drawing.draw_landmarks(
                image,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style())
            
            # 2. Detect Gesture
            gesture = detect_gesture(hand_landmarks.landmark)
            
            # 3. Display Text
            # Get coordinate of the wrist (landmark 0) to place text near hand
            h, w, c = image.shape
            cx, cy = int(hand_landmarks.landmark[0].x * w), int(hand_landmarks.landmark[0].y * h)
            
            cv2.putText(image, gesture, (cx, cy - 20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

    # Show the final image
    cv2.imshow('Real-Time Sign Language Detection', image)

    # Exit on 'q' key
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()