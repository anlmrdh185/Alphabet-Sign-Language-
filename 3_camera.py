import cv2
import mediapipe as mp
import pandas as pd
import pickle

# Load your trained AI
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)

# Open webcam (0 is usually the built-in laptop camera)
cap = cv2.VideoCapture(0)

print("Opening Camera... Press 'q' on your keyboard to quit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    frame = cv2.flip(frame, 1) # Mirror image
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            
            wrist_x = hand_landmarks.landmark[0].x
            wrist_y = hand_landmarks.landmark[0].y
            wrist_z = hand_landmarks.landmark[0].z
            
            row = {}
            
            for i, landmark in enumerate(hand_landmarks.landmark):
                row[f'x{i}'] = landmark.x - wrist_x
                row[f'y{i}'] = landmark.y - wrist_y
                row[f'z{i}'] = landmark.z - wrist_z
            
            live_data = pd.DataFrame([row])
            prediction = model.predict(live_data)[0]
            
            # Put the text on the screen
            cv2.putText(frame, f'Sign: {prediction}', (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)

    cv2.imshow('Sign Language Detector', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()