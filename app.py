import cv2
import mediapipe as mp
import pygame
import time

# -------------------------
# Initialize MediaPipe and Pygame
# -------------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

pygame.init()
pygame.mixer.init()

# -------------------------
# Load chord sounds (C Major Pentatonic-based)
# -------------------------
chords = {
    0: {"sound": pygame.mixer.Sound("sounds/C_Major.wav"), "name": "C Major"},
    1: {"sound": pygame.mixer.Sound("sounds/D_Minor.wav"), "name": "D Minor"},
    2: {"sound": pygame.mixer.Sound("sounds/E_Minor.wav"), "name": "E Minor"},
    3: {"sound": pygame.mixer.Sound("sounds/F_Major.wav"), "name": "F Major"},
    4: {"sound": pygame.mixer.Sound("sounds/G_Major.wav"), "name": "G Major"},
    5: {"sound": pygame.mixer.Sound("sounds/A_Minor.wav"), "name": "A Minor"},
}

# -------------------------
# Finger counting function (with hand type)
# -------------------------
def count_fingers(hand_landmarks, hand_type):
    tips = [4, 8, 12, 16, 20]
    fingers = []

    # Thumb logic depends on left/right hand
    if hand_type == "Right":
        fingers.append(hand_landmarks.landmark[tips[0]].x < hand_landmarks.landmark[tips[0] - 1].x)
    else:
        fingers.append(hand_landmarks.landmark[tips[0]].x > hand_landmarks.landmark[tips[0] - 1].x)

    # Other four fingers
    for tip in tips[1:]:
        fingers.append(hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y)

    return fingers.count(True)

# -------------------------
# Main loop
# -------------------------
cap = cv2.VideoCapture(0)

last_strum_time = 0
cooldown = 1.0  # seconds between strums
last_y = None
active_chord = None

while cap.isOpened():
    success, img = cap.read()
    if not success:
        continue

    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    message = "Show left hand chord + right hand strum"
    current_time = time.time()

    if results.multi_hand_landmarks and results.multi_handedness:
        left_hand = None
        right_hand = None

        # Detect which hand is which
        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            label = handedness.classification[0].label
            if label == "Left":
                left_hand = hand_landmarks
            elif label == "Right":
                right_hand = hand_landmarks

        # Draw both hands
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # Detect chord from left hand
        if left_hand:
            chord_value = count_fingers(left_hand, "Left")
            if chord_value in chords:
                active_chord = chord_value
                cv2.putText(img, f"Chord: {chords[chord_value]['name']}", (10, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Detect strumming motion from right hand
        if right_hand:
            wrist_y = right_hand.landmark[0].y  # Wrist landmark (y position)
            if last_y is not None:
                # If moved downward quickly → strum
                if wrist_y - last_y > 0.02 and active_chord is not None:
                    if current_time - last_strum_time > cooldown:
                        chords[active_chord]["sound"].play()
                        message = f"Strummed: {chords[active_chord]['name']}"
                        last_strum_time = current_time
            last_y = wrist_y

    # Display info
    cv2.putText(img, message, (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

    cv2.imshow("Air Guitar 🎸", img)

    # Quit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
