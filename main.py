import cv2
import os
import tempfile
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import FileResponse
from starlette.background import BackgroundTasks

# Import your existing modules
import PoseModule2 as pm
from ExerciseAiTrainer import (
    Exercise, 
    count_repetition_push_up, 
    count_repetition_squat, 
    count_repetition_bicep_curl, 
    count_repetition_shoulder_press
)

app = FastAPI()

# Initialize the Exercise class once to load models (if strictly necessary)
# If you only use manual counting, you might not need the LSTM model loaded here, 
# but we keep it to ensure the class initializes correctly.
try:
    exercise_instance = Exercise()
except Exception as e:
    print(f"Warning: Model loading failed, but manual counting might still work. Error: {e}")
    exercise_instance = None # Handle gracefully if models missing

def remove_file(path: str):
    """Background task to remove temporary files after response is sent."""
    try:
        os.remove(path)
    except Exception as e:
        print(f"Error removing file {path}: {e}")

@app.post("/api/exercisechecker/analyze_video/")
async def analyze_video(
    background_tasks: BackgroundTasks,
    exercise_type: str = Form(...), # Options: 'push_up', 'squat', 'bicep_curl', 'shoulder_press'
    file: UploadFile = File(...)
):
    # 1. Save the Uploaded File Temporarily
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as input_tmp:
            input_tmp.write(await file.read())
            input_video_path = input_tmp.name
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Could not save uploaded file: {str(e)}")

    # 2. Prepare Output File
    output_video_path = input_video_path.replace(".mp4", "_processed.mp4")

    # 3. Processing Setup
    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        os.remove(input_video_path)
        raise HTTPException(status_code=400, detail="Could not open video file.")

    # Video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    if fps == 0: fps = 30 # Fallback

    # Output Writer (mp4v is widely supported, but for Flutter 'avc1' is often better if available)
    # If this fails on your server, try 'avc1' or 'H264'
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    # Initialize Detector
    detector = pm.posture_detector()
    
    # State variables
    counter = 0
    stage = None
    stage_right = None
    stage_left = None

    # 4. Processing Loop
    # We reconstruct the loop here because we can't use the Streamlit loop in your class
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Pose Detection
        img = detector.find_person(frame)
        landmark_list = detector.find_landmarks(img, draw=False)

        if len(landmark_list) != 0:
            # Route to the specific logic from your ExerciseAiTrainer file
            if exercise_type == 'push_up':
                stage, counter = count_repetition_push_up(
                    detector, img, landmark_list, stage, counter, exercise_instance
                )
            elif exercise_type == 'squat':
                stage, counter = count_repetition_squat(
                    detector, img, landmark_list, stage, counter, exercise_instance
                )
            elif exercise_type == 'bicep_curl':
                stage_right, stage_left, counter = count_repetition_bicep_curl(
                    detector, img, landmark_list, stage_right, stage_left, counter, exercise_instance
                )
            elif exercise_type == 'shoulder_press':
                stage, counter = count_repetition_shoulder_press(
                    detector, img, landmark_list, stage, counter, exercise_instance
                )

            # Draw the Repetition Counter UI
            exercise_instance.repetitions_counter(img, counter)

        # Write frame to output video
        out.write(img)

    # 5. Cleanup
    cap.release()
    out.release()
    
    # Clean up input file immediately
    os.remove(input_video_path)

    # 6. Return Response
    # We add a background task to delete the processed video after it is sent to Flutter
    background_tasks.add_task(remove_file, output_video_path)
    
    return FileResponse(
        output_video_path, 
        media_type="video/mp4", 
        filename="analyzed_exercise.mp4",
        headers={"X-Repetition-Count": str(counter)} # Sending count in header for Flutter
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)