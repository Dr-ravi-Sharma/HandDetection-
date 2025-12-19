import cv2
import dlib
import numpy as np
import mediapipe as mp
import time
import sounddevice as sd
import numpy as np

# Initialize face detector and landmark predictor
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

# Initialize Mediapipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands()

# Tracking variables
talking_frames = 0
silent_frames = 0
mouth_ratios = []
three_finger_start_time = None

def beep_sound():
    frequency = 1000  # Hz
    duration = 0.5  # seconds
    wave = np.sin(2 * np.pi * np.arange(44100 * duration) * frequency / 44100).astype(np.float32)
    sd.play(wave, 44100)
    sd.wait()

def detect_talking(landmarks):
    global talking_frames, silent_frames, mouth_ratios

    mouth_left = landmarks.part(48).x
    mouth_right = landmarks.part(54).x
    mouth_top = landmarks.part(51).y
    mouth_bottom = landmarks.part(57).y

    mouth_width = abs(mouth_right - mouth_left)
    mouth_height = abs(mouth_top - mouth_bottom)

    # Mouth aspect ratio calculation
    mouth_ratio = mouth_height / (mouth_width + 0.001)

    # Smooth values with a median filter
    mouth_ratios.append(mouth_ratio)
    if len(mouth_ratios) > 10:
        mouth_ratios.pop(0)

    smooth_ratio = np.median(mouth_ratios)

    if smooth_ratio > 0.28:
        talking_frames += 1
        silent_frames = 0
    elif smooth_ratio < 0.18:
        silent_frames += 1
        talking_frames = 0

    if talking_frames >= 8:
        return "Talking", (0, 165, 255)
    elif silent_frames >= 8:
        return "Silent", (0, 200, 0)
    else:
        return "Uncertain", (255, 255, 0)

# Detect hand pose
def detect_hand_pose(frame):
    global three_finger_start_time
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            finger_count = 0
            for idx in [8, 12, 16]:
                if hand_landmarks.landmark[idx].y < hand_landmarks.landmark[idx - 2].y:
                    finger_count += 1
            if finger_count == 3:
                if three_finger_start_time is None:
                    three_finger_start_time = time.time()
                elif time.time() - three_finger_start_time >= 5:
                    beep_sound()
                    beep_sound()
                    beep_sound()
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                return True
            else:
                three_finger_start_time = None
    return False

# Emotion detection function
def detect_emotion(landmarks):
    brow_left = landmarks.part(21).y
    brow_right = landmarks.part(22).y
    eye_left = landmarks.part(36).y
    eye_right = landmarks.part(45).y

    if brow_left < eye_left and brow_right < eye_right:
        return "Happy", (0, 255, 0)
    elif brow_left > eye_left and brow_right > eye_right:
        return "Sad", (255, 0, 0)
    else:
        return "Neutral", (255, 255, 0)

# Gaze tracking function
def get_gaze_ratio(eye_points, facial_landmarks, frame):
    left_point = (facial_landmarks.part(eye_points[0]).x, facial_landmarks.part(eye_points[0]).y)
    right_point = (facial_landmarks.part(eye_points[3]).x, facial_landmarks.part(eye_points[3]).y)

    eye_region = frame[left_point[1]:right_point[1], left_point[0]:right_point[0]]
    if eye_region.size == 0:
        return 1.0  # Neutral gaze as fallback

    gray_eye = cv2.cvtColor(eye_region, cv2.COLOR_BGR2GRAY)
    _, threshold_eye = cv2.threshold(gray_eye, 70, 255, cv2.THRESH_BINARY)

    height, width = threshold_eye.shape
    left_side = threshold_eye[:, 0:int(width / 2)]
    right_side = threshold_eye[:, int(width / 2):]

    left_white = cv2.countNonZero(left_side)
    right_white = cv2.countNonZero(right_side)

    gaze_ratio = left_white / (right_white + 0.001)  # Avoid division by zero
    return gaze_ratio

# Initialize Webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Camera not accessible.")
    exit()

frame_skip = 5
counter = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    if counter % frame_skip == 0:
        faces = detector(gray)

    for face in faces:
        landmarks = predictor(gray, face)

        talking_status, talking_color = detect_talking(landmarks)
        emotion_status, emotion_color = detect_emotion(landmarks)
        gaze_ratio = get_gaze_ratio([36, 37, 38, 39, 40, 41], landmarks, frame)

        if gaze_ratio < 0.9:
            gaze_status = "Looking RIGHT"
        elif gaze_ratio > 1.1:
            gaze_status = "Looking LEFT"
        else:
            gaze_status = "Looking CENTER"

        if talking_status == "Talking":
            cv2.rectangle(frame, (face.left(), face.top()), (face.right(), face.bottom()), (0, 165, 255), 3)

        if detect_hand_pose(frame):
            cv2.putText(frame, "Three fingers detected!", (50, 400), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 2)

        cv2.putText(frame, f"Status: {talking_status}", (50, 250), cv2.FONT_HERSHEY_SIMPLEX, 1, talking_color, 2)
        cv2.putText(frame, f"Emotion: {emotion_status}", (50, 300), cv2.FONT_HERSHEY_SIMPLEX, 1, emotion_color, 2)
        cv2.putText(frame, f"Gaze: {gaze_status}", (50, 350), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    counter += 1
    cv2.imshow("Enhanced Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
