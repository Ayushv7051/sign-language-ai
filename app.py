import streamlit as st
import cv2
import pickle
import mediapipe as mp
import numpy as np
import time

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Sign Language AI",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- LOAD MODEL ---
try:
    model_dict = pickle.load(open('./model.p', 'rb'))
    try:
        model = model_dict['model']
    except (TypeError, KeyError):
        model = model_dict
except FileNotFoundError:
    st.error("⚠️ Error: 'model.p' not found. Please check your file path.")
    st.stop()

# --- INITIALIZE MEDIAPIPE ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.3)

# --- CUSTOM CSS STYLES ---
st.markdown("""
    <style>
    .main-title {
        font-size: 3em;
        color: #FF4B4B;
        text-align: center;
        font-weight: bold;
    }
    .sub-text {
        text-align: center;
        font-size: 1.2em;
        color: #555;
    }
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        height: 3em;
    }
    </style>
    """, unsafe_allow_html=True)

# --- SIDEBAR ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2088/2088617.png", width=100)
    st.title("Control Panel")
    
    # Mode Selection
    mode = st.radio("Select Mode:", ["Single Letter", "Sentence Builder"], index=0)
    
    st.markdown("---")
    st.write("### ⚙️ Settings")
    confidence_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.2, 0.05)
    
    st.markdown("---")
    st.info("Press 'Start' to open camera. Press 'Stop' to close it.")

# --- MAIN PAGE ---
st.markdown('<div class="main-title">Sign Language Detector 🤟</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-text">Translate hand gestures into text in real-time.</div>', unsafe_allow_html=True)
st.write("---")

# Layout Columns
col1, col2 = st.columns([2, 1])

with col1:
    st.write("### 📷 Live Feed")
    frame_placeholder = st.empty()
    
    # Start/Stop Buttons
    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        start_btn = st.button("🟢 Start Camera", type="primary")
    with btn_col2:
        stop_btn = st.button("🔴 Stop Camera")

with col2:
    st.write("### 📊 Detection Stats")
    metric_placeholder = st.empty()
    
    if mode == "Sentence Builder":
        st.write("### 📝 Sentence")
        sentence_placeholder = st.empty()
        if st.button("Clear Sentence"):
            st.session_state.sentence = ""

# --- SESSION STATE ---
if 'run_camera' not in st.session_state:
    st.session_state.run_camera = False
if 'sentence' not in st.session_state:
    st.session_state.sentence = ""
if 'last_char' not in st.session_state:
    st.session_state.last_char = ""
if 'char_count' not in st.session_state:
    st.session_state.char_count = 0

# Button Logic
if start_btn:
    st.session_state.run_camera = True
if stop_btn:
    st.session_state.run_camera = False

# --- CAMERA LOOP ---
if st.session_state.run_camera:
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        st.error("Could not access the camera.")
    else:
        while st.session_state.run_camera:
            ret, frame = cap.read()
            if not ret:
                break

            H, W, _ = frame.shape
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(frame_rgb)
            
            predicted_character = "..."
            confidence = 0.0

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                
                # Draw Landmarks
                mp_drawing.draw_landmarks(
                    frame_rgb, 
                    hand_landmarks, 
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style())

                # Extract Data
                data_aux = []
                x_ = []
                y_ = []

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
                    prediction = model.predict([np.asarray(data_aux)])
                    probabilities = model.predict_proba([np.asarray(data_aux)])
                    confidence = max(probabilities[0])
                    predicted_character = str(prediction[0])

                    # Draw Box if confident
                    if confidence > confidence_threshold:
                        x1 = int(min(x_) * W) - 10
                        y1 = int(min(y_) * H) - 10
                        x2 = int(max(x_) * W) - 10
                        y2 = int(max(y_) * H) - 10
                        
                        cv2.rectangle(frame_rgb, (x1, y1), (x2, y2), (0, 255, 0), 4)
                        
                        # Sentence Builder Logic: 
                        # If the same character is held for 15 frames (approx 0.5s), add it.
                        if mode == "Sentence Builder":
                            if predicted_character == st.session_state.last_char:
                                st.session_state.char_count += 1
                                if st.session_state.char_count > 15:
                                    st.session_state.sentence += predicted_character
                                    st.session_state.char_count = 0 # Reset
                                    st.session_state.last_char = "" # Reset to require re-sign
                            else:
                                st.session_state.last_char = predicted_character
                                st.session_state.char_count = 0

                except Exception as e:
                    pass

            # Update UI Elements
            frame_placeholder.image(frame_rgb, channels="RGB")
            
            # Update Metrics
            with metric_placeholder.container():
                st.metric("Detected Letter", predicted_character)
                st.progress(float(confidence))
                st.caption(f"Confidence: {int(confidence * 100)}%")
            
            if mode == "Sentence Builder":
                sentence_placeholder.info(f"Current Sentence: {st.session_state.sentence}")

        cap.release()
else:
    frame_placeholder.image("https://media.istockphoto.com/id/1226328537/vector/image-place-holder-with-a-gray-camera-icon.jpg?s=612x612&w=0&k=20&c=qRydgCNlE44OUSSoz5XadsH7WCkU59-l-dwrvZzhXsI=", caption="Camera is Off")