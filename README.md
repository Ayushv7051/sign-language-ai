# Sign Language AI

This project uses MediaPipe and Machine Learning to detect sign language gestures from a webcam feed.

## Setup Instructions

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/Ayushv7051/sign-language-ai.git
    cd sign-language-ai
    ```

2.  **Create a virtual environment (optional but recommended):**
    ```bash
    python -m venv .venv
    # Windows
    .venv\Scripts\activate
    # Mac/Linux
    source .venv/bin/activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## Usage

### Run the Web App (Streamlit)
To use the interactive web interface:
```bash
streamlit run app.py
```

### Run Inference Script
To run the lightweight inference script:
```bash
python inference_classifier.py
```

## Dataset & Training
The dataset is excluded from this repository due to size. If you wish to retrain the model:
1.  Use `collect_data.py` to capture new images.
2.  Use `create_dataset.py` to process images into `data.pickle`.
3.  Run `train_classifier.py` to train a new model.
