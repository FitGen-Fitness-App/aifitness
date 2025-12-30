# ai_trainer_core.py
import cv2
import mediapipe as mp
import numpy as np
import math
import time
import joblib
from tensorflow.keras.models import load_model
import tensorflow as tf

# Suppress TensorFlow logging to clean up server output
tf.get_logger().setLevel('ERROR')

# --- Helper Functions from Original Code ---

def calculate_angle(a, b, c):
    """Calculates the angle between three points (a, b, c)."""
    # Note: Expects inputs as (x, y, z) lists/arrays from normalized landmarks
    if np.any(np.array([a, b, c]) == 0) or len(a) < 2 or len(b) < 2 or len(c) < 2:
        return -1.0
    a = np.array(a[:2]) # Use only X and Y for angle calculation
    b = np.array(b[:2])
    c = np.array(c[:2])
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    if angle > 180.0:
        angle = 360 - angle
    return angle

def calculate_distance(a, b):
    """Calculates Euclidean distance between two points."""
    # Note: Expects inputs as (x, y, z) lists/arrays
    if np.any(np.array([a, b]) == 0) or len(a) < 2 or len(b) < 2:
        return -1.0
    a = np.array(a[:2])
    b = np.array(b[:2])
    return np.linalg.norm(a - b)

def calculate_y_distance(a, b):
    """Calculates Y-coordinate distance between two points."""
    # Note: Expects inputs as (x, y, z) lists/arrays
    if np.any(np.array([a, b]) == 0) or len(a) < 2 or len(b) < 2:
        return -1.0
    return np.abs(a[1] - b[1])

# --- Landmark Indices ---
mp_pose = mp.solutions.pose
relevant_landmarks_indices = [
    mp_pose.PoseLandmark.LEFT_SHOULDER.value,  # 11 -> 0
    mp_pose.PoseLandmark.RIGHT_SHOULDER.value, # 12 -> 3
    mp_pose.PoseLandmark.LEFT_ELBOW.value,     # 13 -> 6
    mp_pose.PoseLandmark.RIGHT_ELBOW.value,    # 14 -> 9
    mp_pose.PoseLandmark.LEFT_WRIST.value,     # 15 -> 12
    mp_pose.PoseLandmark.RIGHT_WRIST.value,    # 16 -> 15
    mp_pose.PoseLandmark.LEFT_HIP.value,       # 23 -> 18
    mp_pose.PoseLandmark.RIGHT_HIP.value,      # 24 -> 21
    mp_pose.PoseLandmark.LEFT_KNEE.value,      # 25 -> 24
    mp_pose.PoseLandmark.RIGHT_KNEE.value,     # 26 -> 27
    mp_pose.PoseLandmark.LEFT_ANKLE.value,     # 27 -> 30
    mp_pose.PoseLandmark.RIGHT_ANKLE.value     # 28 -> 33
]
# Total features expected: 12 landmarks * 3 coordinates (x, y, z) = 36 values
# Indices in feature vector (normalized coordinates * 3):
# Shoulder: L(0-2), R(3-5); Elbow: L(6-8), R(9-11); Wrist: L(12-14), R(15-17)
# Hip: L(18-20), R(21-23); Knee: L(24-26), R(27-29); Ankle: L(30-32), R(33-35)
# Angle features are calculated based on these normalized coordinates

# --- Posture Detector Class (Simplified) ---

class posture_detector():
    """Simplified version of the posture_detector, primarily for angle calculation and drawing."""
    def __init__(self):
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_pose = mp.solutions.pose
        # Use fixed parameters for server environment
        self.pose = self.mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.landmark_list = []
        self.results = None

    def find_person(self, img):
        """Processes the image to find the pose landmarks (no drawing here)."""
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.pose.process(img_rgb)
        return img

    def find_landmarks(self, img, draw=True):
        """Extracts pixel coordinates (cx, cy) of all 33 landmarks."""
        self.landmark_list = []
        if self.results and self.results.pose_landmarks:
            h, w, c = img.shape
            for id, lm in enumerate(self.results.pose_landmarks.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)
                self.landmark_list.append([id, cx, cy])
        return self.landmark_list

    def find_angle(self, img, p1, p2, p3, draw=True):
        """Calculates and draws the angle between 3 points (p1, p2, p3 are landmark IDs)."""
        if len(self.landmark_list) < max(p1, p2, p3) + 1:
            return -1

        x1, y1 = self.landmark_list[p1][1:]
        x2, y2 = self.landmark_list[p2][1:]
        x3, y3 = self.landmark_list[p3][1:]

        angle = math.degrees(math.atan2(y3 - y2, x3 - x2) - math.atan2(y1 - y2, x1 - x2))
        if angle < 0:
            angle += 360

        if draw:
            # Drawing logic kept for frame annotation
            cv2.line(img, (x1, y1), (x2, y2), (255, 255, 255), 5)
            cv2.line(img, (x3, y3), (x2, y2), (255, 255, 255), 5)
            # Center point
            cv2.circle(img, (x2, y2), 10, (0, 0, 255), cv2.FILLED)
            cv2.circle(img, (x2, y2), 16, (255, 60, 0), 2)
            # Angle text
            cv2.putText(img, str(int(angle)), (x2 - 50, y2 + 60),
                        cv2.FONT_HERSHEY_DUPLEX, 1, (255, 255, 255), 1)

        return angle


# --- Repetition Counting Functions (Externalized from Exercise Class) ---

# These functions are modified to return the updated state and counter,
# and they accept the detector instance for landmark operations.

def count_repetition_push_up(detector, img, landmark_list, stage, counter):
    # Uses landmark IDs: 12, 14, 16 (Right Arm) and 11, 13, 15 (Left Arm)
    right_arm_angle = detector.find_angle(img, 12, 14, 16, draw=False)
    left_arm_angle = detector.find_angle(img, 11, 13, 15, draw=False)
    
    # Simple counting based on the left arm angle (assuming side view)
    if left_arm_angle != -1:
        if left_arm_angle < 220:
            stage = "down"
        if left_arm_angle > 240 and stage == "down":
            stage = "up"
            counter += 1
            
    return stage, counter

def count_repetition_squat(detector, img, landmark_list, stage, counter):
    # Uses landmark IDs: 24, 26, 28 (Right Leg) and 23, 25, 27 (Left Leg)
    right_leg_angle = detector.find_angle(img, 24, 26, 28, draw=False)
    left_leg_angle = detector.find_angle(img, 23, 25, 27, draw=False)
    
    # Simple counting
    if right_leg_angle != -1 and left_leg_angle != -1:
        # Assuming right_leg_angle > 160 is UP state, left_leg_angle < 220 is mid-range UP
        if right_leg_angle > 160 and left_leg_angle < 220: 
             stage = "up" # Renaming for clarity
        # Assuming right_leg_angle < 140 is DOWN state, left_leg_angle > 210 is mid-range DOWN
        if right_leg_angle < 140 and left_leg_angle > 210 and stage == "up":
            stage = "down"
            counter += 1

    return stage, counter

def count_repetition_bicep_curl(detector, img, landmark_list, stage_right, stage_left, counter):
    # Uses landmark IDs: 12, 14, 16 (Right Arm) and 11, 13, 15 (Left Arm)
    right_arm_angle = detector.find_angle(img, 12, 14, 16, draw=False)
    left_arm_angle = detector.find_angle(img, 11, 13, 15, draw=False)

    if right_arm_angle != -1:
        if 160 < right_arm_angle < 200:
            stage_right = "down"
    
    if left_arm_angle != -1:
        if 140 < left_arm_angle < 200:
            stage_left = "down"
            
    # Curl complete (UP state) when both arms are curled and both stages were "down"
    if (stage_right == "down" and right_arm_angle != -1 and 
        (right_arm_angle > 310 or right_arm_angle < 60)) and \
       (stage_left == "down" and left_arm_angle != -1 and 
        (left_arm_angle > 310 or left_arm_angle < 60)):
        
        stage_right = "up"
        stage_left = "up"
        counter += 1
            
    return stage_right, stage_left, counter

def count_repetition_shoulder_press(detector, img, landmark_list, stage, counter):
    # Uses landmark IDs: 12, 14, 16 (Right Arm) and 11, 13, 15 (Left Arm)
    right_arm_angle = detector.find_angle(img, 12, 14, 16, draw=False)
    left_arm_angle = detector.find_angle(img, 11, 13, 15, draw=False)

    if right_arm_angle != -1 and left_arm_angle != -1:
        # DOWN state (arms bent)
        if 280 < right_arm_angle < 360 and 0 < left_arm_angle < 80:
            stage = "down"
        
        # UP state (arms extended)
        if right_arm_angle < 240 and left_arm_angle > 120 and stage == "down":
            stage = "up"
            counter += 1
            
    return stage, counter


# --- Main Exercise Class ---

class Exercise:
    def __init__(self):
        # Load necessary models and components once
        self.lstm_model = None
        self.scaler = None
        self.label_encoder = None
        self.exercise_classes = []
        
        try:
            self.lstm_model = load_model('final_forthesis_bidirectionallstm_and_encoders_exercise_classifier_model.h5')
        except Exception as e:
            print(f"Error loading LSTM model: {e}. Please check the file path.")
            
        try:
            self.scaler = joblib.load('thesis_bidirectionallstm_scaler.pkl')
        except Exception as e:
            print(f"Error loading scaler: {e}. Please check the file path.")
            
        try:
            self.label_encoder = joblib.load('thesis_bidirectionallstm_label_encoder.pkl')
            self.exercise_classes = self.label_encoder.classes_
        except Exception as e:
            print(f"Error loading label encoder: {e}. Please check the file path.")

        # Initialize MediaPipe Pose object
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

    def extract_features(self, landmarks):
        """Extracts angles, normalized distances, and y-distances for classification."""
        features = []
        
        # Check if we have the expected number of normalized coordinates (12 * 3 = 36)
        if len(landmarks) == len(relevant_landmarks_indices) * 3:
            
            # --- Angles (8 features) ---
            # Indices reference the 36-length normalized landmark array
            idx_map = {
                'L_SH': 0, 'R_SH': 3, 'L_EL': 6, 'R_EL': 9, 'L_WR': 12, 'R_WR': 15,
                'L_HI': 18, 'R_HI': 21, 'L_KN': 24, 'R_KN': 27, 'L_AN': 30, 'R_AN': 33
            }
            
            def get_coords(key):
                start = idx_map[key]
                return landmarks[start:start+3]

            angles = [
                # Elbows
                calculate_angle(get_coords('L_SH'), get_coords('L_EL'), get_coords('L_WR')),
                calculate_angle(get_coords('R_SH'), get_coords('R_EL'), get_coords('R_WR')),
                # Knees
                calculate_angle(get_coords('L_HI'), get_coords('L_KN'), get_coords('L_AN')),
                calculate_angle(get_coords('R_HI'), get_coords('R_KN'), get_coords('R_AN')),
                # Hips
                calculate_angle(get_coords('L_SH'), get_coords('L_HI'), get_coords('L_KN')),
                calculate_angle(get_coords('R_SH'), get_coords('R_HI'), get_coords('R_KN')),
                # Shoulders
                calculate_angle(get_coords('L_HI'), get_coords('L_SH'), get_coords('L_EL')),
                calculate_angle(get_coords('R_HI'), get_coords('R_SH'), get_coords('R_EL')),
            ]
            features.extend(angles)

            # --- Distances (12 features) ---
            distances = [
                calculate_distance(get_coords('L_SH'), get_coords('R_SH')),
                calculate_distance(get_coords('L_HI'), get_coords('R_HI')),
                calculate_distance(get_coords('L_HI'), get_coords('L_KN')),
                calculate_distance(get_coords('R_HI'), get_coords('R_KN')),
                calculate_distance(get_coords('L_SH'), get_coords('L_HI')),
                calculate_distance(get_coords('R_SH'), get_coords('R_HI')),
                calculate_distance(get_coords('L_EL'), get_coords('L_KN')),
                calculate_distance(get_coords('R_EL'), get_coords('R_KN')),
                calculate_distance(get_coords('L_WR'), get_coords('L_SH')),
                calculate_distance(get_coords('R_WR'), get_coords('R_SH')),
                calculate_distance(get_coords('L_WR'), get_coords('L_HI')),
                calculate_distance(get_coords('R_WR'), get_coords('R_HI')),
            ]

            # --- Y-coordinate distances (2 features) ---
            y_distances = [
                calculate_y_distance(get_coords('L_EL'), get_coords('L_SH')),
                calculate_y_distance(get_coords('R_EL'), get_coords('R_SH'))
            ]

            # --- Normalization ---
            normalization_factor = -1
            distances_to_check = [
                calculate_distance(get_coords('L_SH'), get_coords('L_HI')),
                calculate_distance(get_coords('R_SH'), get_coords('R_HI')),
                calculate_distance(get_coords('L_HI'), get_coords('L_KN')),
                calculate_distance(get_coords('R_HI'), get_coords('R_KN'))
            ]

            for distance in distances_to_check:
                if distance > 0:
                    normalization_factor = distance
                    break
            
            if normalization_factor <= 0:
                # Fallback factor for safety if all main limbs are missing
                normalization_factor = 0.5 
            
            # Normalize distances
            normalized_distances = [d / normalization_factor if d > 0 else d for d in distances]
            normalized_y_distances = [d / normalization_factor if d > 0 else d for d in y_distances]

            # Combine features (8 Angles + 12 Norm Distances + 2 Norm Y-Distances = 22)
            features.extend(normalized_distances)
            features.extend(normalized_y_distances)

        else:
            # Return placeholder if not enough landmarks
            features = [-1.0] * 22
            
        return features

    def preprocess_frame(self, frame):
        """Processes an image frame to get normalized landmark coordinates."""
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(frame_rgb)
        landmarks = [] # This will hold normalized (x, y, z) for the 12 relevant landmarks
        if results.pose_landmarks:
            for idx in relevant_landmarks_indices:
                landmark = results.pose_landmarks.landmark[idx]
                # Normalized coordinates (0 to 1)
                landmarks.extend([landmark.x, landmark.y, landmark.z])
        # If no landmarks are detected, it returns an empty list, which extract_features handles
        return landmarks

    def draw_styled_text(self, frame, text, position, font=cv2.FONT_HERSHEY_SIMPLEX, font_scale=0.55, 
                        font_color=(255, 255, 255), font_thickness=2, bg_color=(0, 0, 0), padding=5):
        """Draws text with a background box for better visibility."""
        text_size, _ = cv2.getTextSize(text, font, font_scale, font_thickness)
        text_x, text_y = position
        box_coords = ((text_x - padding, text_y + padding), 
                      (text_x + text_size[0] + padding, text_y - text_size[1] - padding))
        cv2.rectangle(frame, box_coords[0], box_coords[1], bg_color, cv2.FILLED)
        cv2.putText(frame, text, (text_x, text_y), font, font_scale, font_color, font_thickness, lineType=cv2.LINE_AA)

    def repetitions_counter(self, img, counter, exercise_name):
        """Draws the exercise name and repetition count on the frame."""
        # Draw black bar at the top
        cv2.rectangle(img, (0, 0), (img.shape[1], 80), (0, 0, 0), -1)

        # Exercise Name
        self.draw_styled_text(img, f"EXERCISE: {exercise_name.upper()}", (10, 30), font_scale=0.7, bg_color=(0, 0, 0))

        # Rep data
        self.draw_styled_text(img, 'REPS', (10, 65), font_scale=0.5, bg_color=(0, 0, 0))
        self.draw_styled_text(img, str(counter), (80, 70), font_scale=1.5, bg_color=(0, 0, 0))
        
    def draw_all_landmarks(self, frame, detector):
        """Draws all MediaPipe landmarks on the frame."""
        if detector.results and detector.results.pose_landmarks:
            detector.mp_draw.draw_landmarks(frame, detector.results.pose_landmarks, 
                                            detector.mp_pose.POSE_CONNECTIONS)
            
    def process_frame_for_exercise(self, frame, exercise_type, current_state):
        """
        Main processing function for a single frame.
        
        Args:
            frame (np.array): The input BGR image frame.
            exercise_type (str): The name of the exercise to count.
            current_state (dict): The current counter and stage state.

        Returns:
            dict: The updated state (counter, stages) and the annotated frame (JPEG bytes).
        """
        detector = posture_detector()
        
        # 1. Detect person and get pixel landmarks (for drawing/counting)
        detector.find_person(frame)
        landmark_list = detector.find_landmarks(frame, draw=False)
        
        # Draw the landmarks on the frame
        self.draw_all_landmarks(frame, detector)

        # 2. Get counting function
        counting_map = {
            'push-up': count_repetition_push_up,
            'squat': count_repetition_squat,
            'barbell biceps curl': count_repetition_bicep_curl,
            'shoulder press': count_repetition_shoulder_press,
        }
        
        # 3. Perform Repetition Counting
        if exercise_type in counting_map and len(landmark_list) > 0:
            count_func = counting_map[exercise_type]
            
            if exercise_type == 'barbell biceps curl':
                stage_right = current_state.get('stage_right')
                stage_left = current_state.get('stage_left')
                counter = current_state.get('counter', 0)
                
                stage_right, stage_left, counter = count_func(detector, frame, landmark_list, stage_right, stage_left, counter)
                
                current_state['stage_right'] = stage_right
                current_state['stage_left'] = stage_left
                current_state['counter'] = counter
                
                # Visualize angles for Bicep Curl
                detector.find_angle(frame, 12, 14, 16, draw=True) # Right elbow angle
                detector.find_angle(frame, 11, 13, 15, draw=True) # Left elbow angle
                
            else:
                stage = current_state.get('stage')
                counter = current_state.get('counter', 0)

                stage, counter = count_func(detector, frame, landmark_list, stage, counter)
                
                current_state['stage'] = stage
                current_state['counter'] = counter
                
                # Visualize angles (adjust points based on exercise for clearer feedback)
                if exercise_type == 'push-up':
                    detector.find_angle(frame, 11, 13, 15, draw=True) # Left elbow angle
                elif exercise_type == 'squat':
                    detector.find_angle(frame, 24, 26, 28, draw=True) # Right knee angle
                elif exercise_type == 'shoulder press':
                    detector.find_angle(frame, 12, 14, 16, draw=True) # Right elbow angle
                    
        # 4. Draw Repetition Counter
        self.repetitions_counter(frame, current_state.get('counter', 0), exercise_type.replace('-', ' ').title())

        # 5. Encode frame to JPEG bytes
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()

        return current_state, frame_bytes