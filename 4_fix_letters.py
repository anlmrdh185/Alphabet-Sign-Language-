import cv2
import mediapipe as mp
import pandas as pd
import time

# 1. Ask the user which letter they want to fix
letter = input("What letter do you want to fix? (e.g., N, T, M): ").upper()
print(f"\nGet your hand ready to sign '{letter}'!")
print("Recording will start automatically. Hold your hand steady...\n")
time.sleep(3) # Give you 3 seconds to get your hand ready

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)

cap = cv2.VideoCapture(0)
new_data = []
frames_captured = 0
MAX_FRAMES = 200 # We will take 200 quick pictures of your hand

while cap.isOpened() and frames_captured < MAX_FRAMES:
    ret, frame = cap.read()
    if not ret: break

    frame = cv2.flip(frame, 1)
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            # The same Relative Math we used before
            wrist_x = hand_landmarks.landmark[0].x
            wrist_y = hand_landmarks.landmark[0].y
            wrist_z = hand_landmarks.landmark[0].z
            
            row = {'label': letter}
            for i, landmark in enumerate(hand_landmarks.landmark):
                row[f'x{i}'] = landmark.x - wrist_x
                row[f'y{i}'] = landmark.y - wrist_y
                row[f'z{i}'] = landmark.z - wrist_z
            
            new_data.append(row)
            frames_captured += 1
            
            # Show progress on screen
            cv2.putText(frame, f'Recording {letter}: {frames_captured}/{MAX_FRAMES}', 
                        (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow('Custom Data Collector', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()

# 2. Save your custom hand data to the main spreadsheet
if new_data:
    df_new = pd.DataFrame(new_data)
    # Open the existing CSV and add this new data to the bottom
    df_new.to_csv('asl_bone_dataset.csv', mode='a', header=False, index=False)
    print(f"\nSUCCESS! 200 frames of your custom '{letter}' have been added to the AI's brain.")
else:
    print("\nFailed to find a hand. Try again in better lighting.")