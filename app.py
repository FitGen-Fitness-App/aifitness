# app.py
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel
from typing import Optional
import numpy as np
import cv2
import json
import base64
# NOTE: Make sure 'ai_trainer_core' exists and contains your Exercise class and posture_detector
from ai_trainer_core import Exercise, posture_detector 
import time
import os
import traceback # Added for detailed error logging

# Initialize FastAPI App
app = FastAPI(title="Fitness AI Coach API")

# Initialize the Exercise AI Trainer Model globally
try:
    AI_MODEL = Exercise()
    print("AI Model and components loaded successfully.")
except Exception as e:
    print(f"Failed to initialize AI Model: {e}")
    AI_MODEL = None 

# --- Pydantic Models ---
class AnalysisResult(BaseModel):
    exercise: str
    counter: int
    stage: Optional[str] = None
    stage_right: Optional[str] = None
    stage_left: Optional[str] = None
    frame_base64: Optional[str] = None 

# --- Global State Management ---
GLOBAL_STATE = {
    'landmarks_window': [],
    'frame_count': 0,
    'current_prediction': "No prediction yet",
    'counters': {'push-up': 0, 'squat': 0, 'barbell biceps curl': 0, 'shoulder press': 0},
    'stages': {'push-up': None, 'squat': None, 'left_bicep_curl': None, 'right_bicep_curl': None, 'shoulder press': None},
    'window_size': 30
}
WINDOW_SIZE = 30 

# --- Helper function to get current state ---
def get_current_state(exercise_key):
    if exercise_key == 'barbell biceps curl':
        return {
            'counter': GLOBAL_STATE['counters'].get(exercise_key, 0),
            'stage_right': GLOBAL_STATE['stages'].get('right_bicep_curl'),
            'stage_left': GLOBAL_STATE['stages'].get('left_bicep_curl')
        }
    else:
        return {
            'counter': GLOBAL_STATE['counters'].get(exercise_key, 0),
            'stage': GLOBAL_STATE['stages'].get(exercise_key)
        }

# --- Helper function to update global state ---
def update_global_state(exercise_key, temp_state):
    GLOBAL_STATE['counters'][exercise_key] = temp_state['counter']
    if exercise_key == 'barbell biceps curl':
        GLOBAL_STATE['stages']['right_bicep_curl'] = temp_state['stage_right']
        GLOBAL_STATE['stages']['left_bicep_curl'] = temp_state['stage_left']
    else:
        GLOBAL_STATE['stages'][exercise_key] = temp_state['stage']

# --- Endpoint for Resetting State ---
@app.post("/api/exercisechecker/reset-state")
def reset_state():
    """Resets the global state (counters and landmark window) for a new session."""
    global GLOBAL_STATE
    GLOBAL_STATE = {
        'landmarks_window': [],
        'frame_count': 0,
        'current_prediction': "No prediction yet",
        'counters': {'push-up': 0, 'squat': 0, 'barbell biceps curl': 0, 'shoulder press': 0},
        'stages': {'push-up': None, 'squat': None, 'left_bicep_curl': None, 'right_bicep_curl': None, 'shoulder press': None},
        'window_size': 30
    }
    return {"message": "AI Trainer state has been reset."}


# --- NEW Endpoint: Video File Analysis (Final Robust Version) ---
@app.post("/api/exercisechecker/analyze-video", response_model=AnalysisResult)
async def analyze_video(
    video_file: UploadFile = File(...),
    exercise_name: str = Form("Auto-Detect")
):
    print(f"--- START VIDEO ANALYSIS: {video_file.filename} for exercise {exercise_name} ---")

    if AI_MODEL is None:
        raise HTTPException(status_code=503, detail="AI Model not initialized.")

    # 1. Setup and State Reset
    reset_state()
    cap = None
    
    temp_video_path = f"temp_{int(time.time())}_{video_file.filename}"

    try:
        # Step 1a: File Saving
        print(f"Saving temporary file to: {temp_video_path}")
        content = await video_file.read()
        with open(temp_video_path, "wb") as buffer:
            buffer.write(content)
        print(f"File successfully saved. Size: {len(content)} bytes.")

        # Step 2: Video Opening
        print("Attempting to open video with OpenCV...")
        cap = cv2.VideoCapture(temp_video_path)

        if not cap.isOpened():
            print(f"ERROR: OpenCV failed to open video file at {temp_video_path}")
            raise HTTPException(status_code=400, detail="Could not open video file (OpenCV failure).")

        print("Video opened successfully. Starting frame processing loop...")

        # --- AI PROCESSING LOOP ---
        final_frame_bytes = None
        exercise_key_used = exercise_name.lower().replace(' ', '-')
        
        if exercise_key_used == 'auto-detect':
            # Fallback for now if LSTM isn't fully integrated for video classification
            exercise_key_used = 'push-up' 
            
        frame_number = 0
        temp_state = {} 
        last_stage = None # For debugging stage changes

        # NESTED TRY/FINALLY: Ensures cap.release() runs even if AI processing fails
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break 
                
                frame_number += 1
                
                current_state = get_current_state(exercise_key_used)
                
                # Core AI processing and annotation
                temp_state, frame_bytes_out = AI_MODEL.process_frame_for_exercise(
                    frame, 
                    exercise_key_used, 
                    current_state
                )
                
                update_global_state(exercise_key_used, temp_state)

                if frame_bytes_out:
                    final_frame_bytes = frame_bytes_out
                
                # Stage Change Debugging
                current_stage = temp_state.get('stage')
                if current_stage != last_stage:
                     print(f"--- STAGE CHANGE --- Frame {frame_number}: Stage changed from {last_stage} to {current_stage}. Reps: {GLOBAL_STATE['counters'][exercise_key_used]}")
                     last_stage = current_stage
                elif frame_number % 50 == 0: 
                     print(f"Frame {frame_number} (No Change): Reps: {GLOBAL_STATE['counters'][exercise_key_used]}, Stage: {current_stage}")

        
        finally:
             # CRITICAL: Release the OpenCV file lock immediately after the loop/crash
             if cap is not None:
                 cap.release()
                 print("OpenCV video capture resource released.")
        
        # --- Prepare the final response ---
        final_count = GLOBAL_STATE['counters'].get(exercise_key_used, 0)
        
        frame_base64 = None
        if final_frame_bytes:
            frame_base64 = base64.b64encode(final_frame_bytes).decode('utf-8')

        print(f"Video analysis complete. Final Reps: {final_count}, Frames: {frame_number}")
        
        # Ensure state keys are accessed safely
        stage_result = temp_state.get('stage') if temp_state else None
        stage_right_result = temp_state.get('stage_right') if temp_state else None
        stage_left_result = temp_state.get('left_bicep_curl') if temp_state else None

        return AnalysisResult(
            exercise=exercise_key_used.replace('-', ' ').title(),
            counter=final_count,
            stage=stage_result, 
            stage_right=stage_right_result,
            stage_left=stage_left_result,
            frame_base64=frame_base64 # Sends the final annotated image to Flutter
        )

    except Exception as e:
        # Catch and log any crash within the main processing (before finally)
        print("\n!!! CRASH DETECTED IN VIDEO ENDPOINT !!!")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Internal Server Error during video analysis: {e}")

    finally:
        # Step 3: Cleanup (Guaranteed to run AFTER cap.release() runs)
        if os.path.exists(temp_video_path):
            os.remove(temp_video_path)
            print(f"Cleaned up temporary file: {temp_video_path}")


# --- Endpoint: User-Selected Exercise (Live Camera/Single Frame) ---
@app.post("/api/exercisechecker/analyze-exercise-frame", response_model=AnalysisResult)
async def analyze_exercise_frame(
    frame_file: UploadFile = File(...), 
    exercise_name: str = Form(...) 
):
    """
    Handles a single frame for repetition counting of a USER-SELECTED exercise.
    Bypasses the LSTM classification step.
    """
    if AI_MODEL is None:
        raise HTTPException(status_code=503, detail="AI Model not initialized.")

    # Read Frame
    frame_bytes = await frame_file.read()
    np_arr = np.frombuffer(frame_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if frame is None:
        raise HTTPException(status_code=400, detail="Could not decode image file.")

    # Map input name to internal key
    exercise_key = exercise_name.lower().replace(' ', '-')
    
    if exercise_key not in AI_MODEL.exercise_classes: 
         return AnalysisResult(exercise="Unknown Exercise", counter=0)

    # Get and process state
    current_state = get_current_state(exercise_key)
    
    temp_state, frame_bytes_out = AI_MODEL.process_frame_for_exercise(
        frame, 
        exercise_key, 
        current_state
    )

    update_global_state(exercise_key, temp_state)
        
    # Prepare the response model
    return AnalysisResult(
        exercise=exercise_key.replace('-', ' ').title(),
        counter=GLOBAL_STATE['counters'][exercise_key],
        stage=temp_state.get('stage'),
        stage_right=temp_state.get('stage_right'),
        stage_left=temp_state.get('left_bicep_curl'),
        frame_base64=base64.b64encode(frame_bytes_out).decode('utf-8')
    )


# --- OLD Endpoint: Auto-Detect (Uses LSTM) ---
@app.post("/api/exercisechecker/auto-classify-frame", response_model=AnalysisResult)
async def auto_classify_frame(frame_file: UploadFile = File(...)):
    """
    Handles a single frame for auto-classification (LSTM) AND repetition counting.
    """
    if AI_MODEL is None or AI_MODEL.lstm_model is None:
        raise HTTPException(status_code=503, detail="AI Model not initialized. Check server logs.")

    # Read Frame
    frame_bytes = await frame_file.read()
    np_arr = np.frombuffer(frame_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Could not decode image file.")

    # Preprocess, Feature Extraction, and Classification
    landmarks_norm = AI_MODEL.preprocess_frame(frame)
    features = AI_MODEL.extract_features(landmarks_norm)

    global GLOBAL_STATE
    
    # State update for LSTM window
    if len(features) == 22 and all(f != -1.0 for f in features):
        GLOBAL_STATE['landmarks_window'].append(features)
    
    GLOBAL_STATE['frame_count'] += 1
    current_prediction = GLOBAL_STATE['current_prediction']

    # Classification (runs every WINDOW_SIZE frames)
    if len(GLOBAL_STATE['landmarks_window']) == GLOBAL_STATE['window_size']:
        landmarks_window_np = np.array(GLOBAL_STATE['landmarks_window']).flatten().reshape(1, -1)
        scaled_landmarks_window = AI_MODEL.scaler.transform(landmarks_window_np)
        scaled_landmarks_window = scaled_landmarks_window.reshape(1, WINDOW_SIZE, 22)

        prediction = AI_MODEL.lstm_model.predict(scaled_landmarks_window, verbose=0)
        predicted_class_idx = np.argmax(prediction, axis=1)[0]

        if predicted_class_idx < len(AI_MODEL.exercise_classes):
            current_prediction = AI_MODEL.exercise_classes[predicted_class_idx]
        
        GLOBAL_STATE['landmarks_window'] = []
        GLOBAL_STATE['frame_count'] = 0
        GLOBAL_STATE['current_prediction'] = current_prediction
    
    # Repetition Counting Logic for the PREDICTED Exercise
    exercise_to_count = current_prediction
    
    if exercise_to_count in GLOBAL_STATE['counters']:
        
        current_state = get_current_state(exercise_to_count)
        
        temp_state, frame_bytes_out = AI_MODEL.process_frame_for_exercise(
            frame, 
            exercise_to_count, 
            current_state
        )

        update_global_state(exercise_to_count, temp_state)
        
        return AnalysisResult(
            exercise=exercise_to_count.replace('-', ' ').title(),
            counter=GLOBAL_STATE['counters'][exercise_to_count],
            stage=temp_state.get('stage'),
            stage_right=temp_state.get('stage_right'),
            stage_left=temp_state.get('left_bicep_curl'),
            frame_base64=base64.b64encode(frame_bytes_out).decode('utf-8')
        )
    
    # If no prediction or invalid state, return placeholder
    empty_frame_bytes = cv2.imencode('.jpg', frame)[1].tobytes()

    return AnalysisResult(
        exercise=current_prediction.replace('-', ' ').title(),
        counter=0,
        frame_base64=base64.b64encode(empty_frame_bytes).decode('utf-8')
    )