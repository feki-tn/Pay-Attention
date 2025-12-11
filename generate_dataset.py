import cv2
import mediapipe as mp
import numpy as np
import csv
from datetime import datetime

# Initialize MediaPipe
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# State
state = "concentrated"
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
raw_file = f"datasets/raw_{timestamp}.csv"
norm_file = f"datasets/norm_{timestamp}.csv"

# Auto-save settings
import time
last_save_time = time.time()
SAVE_INTERVAL = 0.5  # seconds between auto-saves

# CSV headers
headers = ['label']
for i in range(478):
    headers.extend([f'x{i}', f'y{i}', f'z{i}'])

with open(raw_file, 'w', newline='') as f:
    csv.writer(f).writerow(headers)
with open(norm_file, 'w', newline='') as f:
    csv.writer(f).writerow(headers)

print(f"SPACE=toggle | S=save | Q=quit | State: {state}")

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(frame_rgb)
    
    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0]
        
        # Extract raw landmarks
        raw_lm = []
        for lm in landmarks.landmark:
            raw_lm.extend([lm.x, lm.y, lm.z])
        
        # Face-centered normalization
        lm_array = np.array(raw_lm).reshape(478, 3)
        center = np.mean(lm_array, axis=0)
        centered = lm_array - center
        scale = np.max(np.linalg.norm(centered, axis=1))
        if scale > 0:
            normalized = (centered / scale).flatten().tolist()
        else:
            normalized = centered.flatten().tolist()
        
        # Draw landmarks
        mp.solutions.drawing_utils.draw_landmarks(
            frame,
            landmarks,
            mp_face_mesh.FACEMESH_TESSELATION,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp.solutions.drawing_styles.get_default_face_mesh_tesselation_style()
        )
        
        # Display
        cv2.putText(frame, f"State: {state}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    cv2.imshow('Data Collection', frame)
    
    # Auto-save every SAVE_INTERVAL seconds
    current_time = time.time()
    if results.multi_face_landmarks and (current_time - last_save_time) >= SAVE_INTERVAL:
        with open(raw_file, 'a', newline='') as f:
            csv.writer(f).writerow([state] + raw_lm)
        with open(norm_file, 'a', newline='') as f:
            csv.writer(f).writerow([state] + normalized)
        last_save_time = current_time
    
    key = cv2.waitKey(1) & 0xFF
    
    if key == ord(' '):
        state = "distracted" if state == "concentrated" else "concentrated"
        print(f"State: {state}")
    
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
face_mesh.close()
print("Done")