import cv2
import mediapipe as mp
import numpy as np
import joblib
import time
import winsound

model = joblib.load("model/model.pkl")

MAX_TIME = 5 #Time threashold in seconds

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)

distracted_start = None
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    results = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    
    if results.multi_face_landmarks:
        raw_lm = []
        for lm in results.multi_face_landmarks[0].landmark:
            raw_lm.extend([lm.x, lm.y, lm.z])
        
        lm_array = np.array(raw_lm).reshape(478, 3)
        center = np.mean(lm_array, axis=0)
        centered = lm_array - center
        scale = np.max(np.linalg.norm(centered, axis=1))
        normalized = (centered / scale).flatten() if scale > 0 else centered.flatten()
        
        prediction = model.predict([normalized])[0]
        
        if prediction == "distracted":
            if distracted_start is None:
                distracted_start = time.time()
            elif time.time() - distracted_start >= MAX_TIME:
                winsound.Beep(1000, 500)
        else:
            distracted_start = None
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
face_mesh.close()