# Pay Attention

A real-time concentration monitoring system using MediaPipe face landmarks and machine learning to detect when users are distracted and provide audio alerts.

## Overview

This project monitors user concentration through webcam analysis. It uses MediaPipe to extract 478 facial landmarks and a Random Forest classifier to predict whether the user is concentrated or distracted. When distraction is detected for a configurable period, the system plays audio alerts.

## Features

- Real-time face landmark detection using MediaPipe
- Face-centered normalization for position and scale invariance
- Custom dataset collection tool
- Random Forest classification
- Configurable audio alerts for sustained distraction
- Jupyter notebook for training analysis and visualization

## Requirements
```
opencv-python>=4.8.0
mediapipe>=0.10.0
numpy>=1.24.0
pandas>=2.0.0
scikit-learn>=1.3.0
joblib>=1.3.0
matplotlib>=3.7.0
jupyter>=1.0.0
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd concentration-detection
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Project Structure
```
concentration-detection/
├── datasets/              # CSV files with landmark data
│   ├── raw_*.csv         # Raw facial landmarks
│   └── norm_*.csv        # Normalized landmarks
├── model/                # Trained models
│   └── model.pkl         # Random Forest model
├── generate_dataset.py   # Data collection script
├── test_model.py        # Model testing with live predictions
├── main.py              # Background monitoring system
├── train_model.ipynb    # Training and analysis notebook
├── requirements.txt     # Python dependencies
└── README.md
```

## Usage

### 1. Data Collection

Collect training data using your webcam:
```bash
python generate_dataset.py
```

**Controls:**
- `SPACE` - Toggle between "concentrated" and "distracted" states
- `Q` - Quit and save data

The script automatically saves frames every 0.5 seconds. Collect at least 50+ samples per class for best results.

**Tips:**
- For "concentrated": Look at the screen naturally
- For "distracted": Look away, check phone, yawn, etc.
- Vary lighting conditions and head positions

### 2. Model Training

Open and run the Jupyter notebook:
```bash
jupyter notebook train_model.ipynb
```

The notebook includes:
- Data loading and preprocessing
- Feature normalization comparison
![Comparision](screenshots/rawVSNorm.png)
- Random Forest training
- Model evaluation with confusion matrix and classification report
- Model export to `model/model.pkl`

**Hyperparameters:**
- `n_estimators=100`
- `max_depth=20`
- `min_samples_split=5`
- `min_samples_leaf=2`

### 3. Testing

Test the trained model with real-time predictions:
```bash
python test_model.py
```

You'll see:
- Live video feed with face landmarks drawn
- Current prediction (Concentrated/Distracted)
- Confidence percentages for both classes

Press `Q` to quit.

### 4. Background Monitoring

Run the monitoring system: