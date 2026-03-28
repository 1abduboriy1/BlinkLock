import cv2
import mediapipe as mp
import time
import math
import numpy as np

# --- Configuration & Thresholds ---
EAR_THRESH = 0.23         # Raised slightly: Triggers a "close" sooner during a fast blink
EAR_OPEN_THRESH = 0.245   # Lowered: You don't have to open your eye as wide to finish the blink
WINK_THRESH_LOW = 0.21    # Raised: Your closed eye doesn't need to be squeezed tight
WINK_THRESH_HIGH = 0.23   # Lowered drastically: Your open eye doesn't need to be stretched wide
BLINK_TIME_WINDOW = 2.0   # Max seconds allowed to complete 3 blinks
WINK_DURATION = 0.8       # Slightly faster: Seconds a wink must be held to unlock
PIN_CODE = "1234"         # Fallback PIN

# MediaPipe Setup
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Landmark indices for eyes
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]

def euclidean_distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

def calculate_ear(landmarks, eye_indices, img_w, img_h):
    # Convert normalized coordinates to pixel coordinates
    pts = [(landmarks.landmark[i].x * img_w, landmarks.landmark[i].y * img_h) for i in eye_indices]
    
    # EAR Formula
    vertical_1 = euclidean_distance(pts[1], pts[5])
    vertical_2 = euclidean_distance(pts[2], pts[4])
    horizontal = euclidean_distance(pts[0], pts[3])
    
    if horizontal == 0:
        return 0.0
    return (vertical_1 + vertical_2) / (2.0 * horizontal)

def main():
    cap = cv2.VideoCapture(0)
    
    # --- State Machine Variables ---
    state = "UNLOCKED"          # States: UNLOCKED, LOCKED
    
    # Debounce / Blink counting state
    is_eye_closed = False
    blink_count = 0
    first_blink_time = 0.0
    
    # Wink state
    wink_start_time = None
    
    # PIN state
    key_buffer = ""

    print("BlinkLock initialized. Press 'q' to quit.")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
            
        frame = cv2.flip(frame, 1) # Mirror image
        img_h, img_w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)

        left_ear, right_ear, avg_ear = 0.0, 0.0, 0.0

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0]
            left_ear = calculate_ear(landmarks, LEFT_EYE_IDX, img_w, img_h)
            right_ear = calculate_ear(landmarks, RIGHT_EYE_IDX, img_w, img_h)
            avg_ear = (left_ear + right_ear) / 2.0

            # STATE MACHINE: UNLOCKED -> Wait for 3 rapid blinks
            if state == "UNLOCKED":
                # Timeout logic: Reset counter if time window exceeded
                if blink_count > 0 and (time.time() - first_blink_time > BLINK_TIME_WINDOW):
                    blink_count = 0
                    is_eye_closed = False

                # Debounced Blink Detection (Software Schmitt Trigger)
                if avg_ear < EAR_THRESH and not is_eye_closed:
                    is_eye_closed = True
                
                elif avg_ear > EAR_OPEN_THRESH and is_eye_closed:
                    is_eye_closed = False
                    blink_count += 1
                    
                    if blink_count == 1:
                        first_blink_time = time.time()
                        
                    if blink_count >= 3:
                        state = "LOCKED"
                        blink_count = 0
                        key_buffer = "" # Clear buffer on lock

            # STATE MACHINE: LOCKED -> Wait for deliberate wink or PIN
            elif state == "LOCKED":
                # Check for deliberate wink (one eye open, one closed)
                is_left_winking = left_ear < WINK_THRESH_LOW and right_ear > WINK_THRESH_HIGH
                is_right_winking = right_ear < WINK_THRESH_LOW and left_ear > WINK_THRESH_HIGH
                
                if is_left_winking or is_right_winking:
                    if wink_start_time is None:
                        wink_start_time = time.time()
                    elif (time.time() - wink_start_time) >= WINK_DURATION:
                        state = "UNLOCKED"
                        wink_start_time = None
                        blink_count = 0 # Reset counters
                else:
                    # Debounce: If wink is interrupted, reset timer
                    wink_start_time = None

        # --- UI & Overlay Rendering ---
        cv2.putText(frame, f"EAR: {avg_ear:.2f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(frame, f"State: {state}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if state == "UNLOCKED" else (0, 0, 255), 2)
        
        if state == "UNLOCKED":
            cv2.putText(frame, f"Blink Count: {blink_count}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        elif state == "LOCKED":
            # Draw semi-transparent lock overlay
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (img_w, img_h), (0, 0, 50), -1)
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
            
            # Lock Text
            text = "LOCKED"
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 3, 5)[0]
            text_x = (img_w - text_size[0]) // 2
            text_y = (img_h + text_size[1]) // 2
            cv2.putText(frame, text, (text_x, text_y), cv2.FONT_HERSHEY_DUPLEX, 3, (0, 0, 255), 5)
            
            cv2.putText(frame, "Wink for 1s or type PIN to unlock", (text_x - 50, text_y + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("BlinkLock State Machine", frame)

        # --- Keyboard PIN Fallback & Exit ---
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif state == "LOCKED" and key != 255:
            # Capture keyboard input for PIN
            key_buffer += chr(key)
            if key_buffer.endswith(PIN_CODE):
                state = "UNLOCKED"
                key_buffer = ""

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()