import cv2
import mediapipe as mp
import numpy as np
import joblib

# Load trained model
model_path = "model/model.pkl"
model = joblib.load(model_path)
print("Model loaded")

# Initialize MediaPipe
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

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
            normalized = (centered / scale).flatten()
        else:
            normalized = centered.flatten()
        
        # Draw landmarks
        mp.solutions.drawing_utils.draw_landmarks(
            frame,
            landmarks,
            mp_face_mesh.FACEMESH_TESSELATION,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp.solutions.drawing_styles.get_default_face_mesh_tesselation_style()
        )
        
        # Predict
        prediction = model.predict([normalized])[0]
        proba = model.predict_proba([normalized])[0]
        
        # Get probabilities for each class
        classes = model.classes_
        prob_dict = {classes[i]: proba[i] * 100 for i in range(len(classes))}
        
        concentrated_prob = prob_dict.get('concentrated', 0)
        distracted_prob = prob_dict.get('distracted', 0)
        
        # Display prediction
        color = (0, 255, 0) if prediction == "concentrated" else (0, 0, 255)
        cv2.putText(frame, f"State: {prediction}", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.putText(frame, f"Concentrated: {concentrated_prob:.1f}%", 
                    (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Distracted: {distracted_prob:.1f}%", 
                    (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    cv2.imshow('Concentration Detection', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
face_mesh.close()
print("Done")