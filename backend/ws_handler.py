import os
import base64
import cv2
import numpy as np
import socketio
import mediapipe as mp
from dotenv import load_dotenv
from supabase import create_client, Client
from inference import run_inference
from landmark_analysis import compute_symmetry

load_dotenv()

supabase_url = os.getenv("SUPABASE_URL")
supabase_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY")
if supabase_url and supabase_key:
    supabase: Client = create_client(supabase_url, supabase_key)
else:
    supabase = None

sio = socketio.AsyncServer(async_mode='asgi', cors_allowed_origins='*')
sio_app = socketio.ASGIApp(sio)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)

@sio.on("connect")
async def connect(sid, environ):
    pass

@sio.on("analyze_frame")
async def analyze_frame(sid, data):
    try:
        # Decode base64 JPEG
        if "," in data:
            data = data.split(",")[1]
        img_data = base64.b64decode(data)
        np_arr = np.frombuffer(img_data, np.uint8)
        frame_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame_bgr is None:
            return
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        
        # MediaPipe landmark extraction wrapped in try/except
        try:
            results = face_mesh.process(frame_rgb)
            if not results.multi_face_landmarks:
                await sio.emit("analysis_result", {"status": "no_face_detected"}, room=sid)
                return
            landmarks_list = results.multi_face_landmarks[0].landmark
            landmarks_filtered = landmarks_list[:468]  # Ensure 468 points
            landmarks_array = np.array([[lmk.x, lmk.y, lmk.z] for lmk in landmarks_filtered], dtype=np.float32)
            landmarks_flat = landmarks_array.flatten()  # 1404
        except Exception:
            await sio.emit("analysis_result", {"status": "no_face_detected"}, room=sid)
            return

        # Inference pipeline
        grade_index, confidence = run_inference(frame_rgb, landmarks_flat)
        
        # Symmetry computation
        symmetry_data = compute_symmetry(landmarks_array)
        
        # Result JSON assembly
        result = {
            "status": "success",
            "predicted_grade_index": grade_index,
            "confidence": confidence,
            "metrics": symmetry_data
        }
        
        # Emit to client
        await sio.emit("analysis_result", result, room=sid)
        
        # Persist to Supabase
        if supabase:
            try:
                # Fire and forget / swallow error
                supabase.table("analysis_history").insert(result).execute()
            except Exception:
                pass
                
    except Exception as e:
        print("Frame error:", e)
