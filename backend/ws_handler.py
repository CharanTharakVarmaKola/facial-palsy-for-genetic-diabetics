import os
import base64
import datetime
import cv2
import numpy as np
import socketio
import time
from collections import deque
from dotenv import load_dotenv
from supabase import create_client, Client
from inference import run_inference, MODULE_MODE
from landmark_analysis import compute_symmetry

load_dotenv()

supabase_url = os.getenv("SUPABASE_URL")
supabase_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY")
if supabase_url and supabase_key:
    supabase: Client = create_client(supabase_url, supabase_key)
else:
    supabase = None

# Socket.IO CORS - allow all in dev, or specific origins from env
_sio_cors_env = os.getenv("SOCKETIO_CORS", "")
if _sio_cors_env:
    _sio_cors = _sio_cors_env.split(",")
else:
    # Allow all common development origins
    _sio_cors = ["http://localhost:3000", "http://localhost:5173", "http://127.0.0.1:5173", "*"]

sio = socketio.AsyncServer(async_mode='asgi', cors_allowed_origins=_sio_cors)
sio_app = socketio.ASGIApp(sio)

# ── Rate limiting state ─────────────────────────────────────────────────────────
# Per-session frame timestamps (max 30 entries)
_session_frame_timestamps: dict[str, deque] = {}
# Per-session previous landmarks for movement tracking
_session_prev_landmarks: dict[str, np.ndarray] = {}

# Rate limit config
RATE_LIMIT_WINDOW_SECONDS = 2
RATE_LIMIT_MAX_FRAMES = 40  # 20 FPS ceiling

# ── MediaPipe Face Mesh (works across mediapipe versions) ──────────────────────
try:
    # mediapipe >= 0.10 Tasks API
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    _MODEL_ASSET = os.path.join(os.path.dirname(__file__), "face_landmarker.task")

    def _get_face_detector():
        if os.path.exists(_MODEL_ASSET):
            base_options = mp_python.BaseOptions(model_asset_path=_MODEL_ASSET)
            options = mp_vision.FaceLandmarkerOptions(
                base_options=base_options,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            return mp_vision.FaceLandmarker.create_from_options(options), "tasks"
        raise FileNotFoundError("face_landmarker.task not found, falling back")

    _face_landmarker, _mp_mode = _get_face_detector()

    def detect_landmarks(frame_rgb):
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = _face_landmarker.detect(mp_image)
        if not result.face_landmarks:
            return None
        lmks = result.face_landmarks[0][:468]
        return np.array([[lmk.x, lmk.y, lmk.z] for lmk in lmks], dtype=np.float32)

except Exception:
    # Fallback: legacy solutions API (mediapipe < 0.10 or tasks model missing)
    try:
        import mediapipe as mp
        _mp_face_mesh = mp.solutions.face_mesh
        _face_mesh_legacy = _mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        _mp_mode = "legacy"

        def detect_landmarks(frame_rgb):
            results = _face_mesh_legacy.process(frame_rgb)
            if not results.multi_face_landmarks:
                return None
            lmks = results.multi_face_landmarks[0].landmark[:468]
            return np.array([[lmk.x, lmk.y, lmk.z] for lmk in lmks], dtype=np.float32)

    except Exception as e:
        print(f"[WARN] MediaPipe unavailable: {e}. Face detection disabled.")
        _mp_mode = "none"

        def detect_landmarks(frame_rgb):
            return None


@sio.on("connect")
async def connect(sid, environ):
    # Initialize rate limiting and tracking state for new session
    _session_frame_timestamps[sid] = deque(maxlen=30)
    _session_prev_landmarks[sid] = None
    print(f"[WS] Session {sid} connected")


@sio.on("disconnect")
async def disconnect(sid):
    # Clean up session state
    if sid in _session_frame_timestamps:
        del _session_frame_timestamps[sid]
    if sid in _session_prev_landmarks:
        del _session_prev_landmarks[sid]
    print(f"[WS] Session {sid} disconnected")


@sio.on("analyze_frame")
async def analyze_frame(sid, data):
    start_time = time.perf_counter()
    
    # ── Rate limiting ──────────────────────────────────────────────────────────
    if sid not in _session_frame_timestamps:
        _session_frame_timestamps[sid] = deque(maxlen=30)
    
    timestamps = _session_frame_timestamps[sid]
    current_time = time.time()
    timestamps.append(current_time)
    
    # Count frames in the last 2 seconds
    cutoff_time = current_time - RATE_LIMIT_WINDOW_SECONDS
    frames_in_window = sum(1 for t in timestamps if t > cutoff_time)
    
    if frames_in_window > RATE_LIMIT_MAX_FRAMES:
        await sio.emit("analysis_result", {
            "status": "rate_limited",
            "retry_after_ms": 500
        }, room=sid)
        return
    
    # Payload size limit: ~5MB max (reasonable for 1280x720 JPEG at quality 80)
    MAX_PAYLOAD_SIZE = 5 * 1024 * 1024  # 5MB
    if len(data) > MAX_PAYLOAD_SIZE:
        print(f"[SECURITY] Rejecting oversized frame from {sid}: {len(data)} bytes")
        await sio.emit("analysis_result", {"status": "error", "error": "Frame too large"}, room=sid)
        return
    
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

        # MediaPipe landmark extraction
        try:
            landmarks_array = detect_landmarks(frame_rgb)
            if landmarks_array is None:
                await sio.emit("analysis_result", {"status": "no_face_detected"}, room=sid)
                return
            landmarks_flat = landmarks_array.flatten()  # 1404
            
            # ── Inter-frame movement tracking ─────────────────────────────────────────
            movement_asymmetry = None
            prev_landmarks = _session_prev_landmarks.get(sid)
            if prev_landmarks is not None and prev_landmarks.shape == landmarks_array.shape:
                # Compute per-landmark Euclidean displacement
                frame_delta = np.linalg.norm(landmarks_array - prev_landmarks, axis=1)  # Shape: (468,)
                
                # Landmark indices for bilateral pairs
                ORAL_LEFT, ORAL_RIGHT = 61, 291    # Oral commissure
                BROW_LEFT, BROW_RIGHT = 70, 300    # Brow
                EYE_LEFT, EYE_RIGHT = 33, 263       # Eye corner
                
                # Displacement magnitudes for each landmark
                oral_left_disp = frame_delta[ORAL_LEFT]
                oral_right_disp = frame_delta[ORAL_RIGHT]
                brow_left_disp = frame_delta[BROW_LEFT]
                brow_right_disp = frame_delta[BROW_RIGHT]
                eye_left_disp = frame_delta[EYE_LEFT]
                eye_right_disp = frame_delta[EYE_RIGHT]
                
                # Movement asymmetry ratios (0 = symmetric movement, 1 = completely asymmetric)
                oral_asym = abs(oral_left_disp - oral_right_disp) / (oral_left_disp + oral_right_disp + 1e-6)
                brow_asym = abs(brow_left_disp - brow_right_disp) / (brow_left_disp + brow_right_disp + 1e-6)
                eye_asym = abs(eye_left_disp - eye_right_disp) / (eye_left_disp + eye_right_disp + 1e-6)
                
                movement_asymmetry = {
                    "oral": float(oral_asym),
                    "brow": float(brow_asym),
                    "eye": float(eye_asym)
                }
        except Exception as e:
            print("Landmark error:", e)
            await sio.emit("analysis_result", {"status": "no_face_detected"}, room=sid)
            return

        # Symmetry computation (must be done before inference)
        symmetry_data = compute_symmetry(landmarks_array)
        symmetry_data["symmetry_score"] = float(
            sum(symmetry_data["symmetry_vector"]) / max(1, len(symmetry_data["symmetry_vector"]))
        )

        # Inference pipeline (pass symmetry_dict for dual-mode support)
        symmetry_dict = {
            "symmetry_score": symmetry_data["symmetry_score"],
            "movement_asymmetry_ratio": movement_asymmetry
        }
        grade_index, confidence = run_inference(frame_rgb, landmarks_flat, symmetry_dict)

        # House-Brackmann grade mapping
        hb_grades = ["Normal", "I", "II", "III", "IV", "V", "VI"]
        predicted_grade = hb_grades[grade_index] if 0 <= grade_index < len(hb_grades) else "Unknown"

        # Result JSON — include landmarks, inference mode, and movement tracking
        result = {
            "status": "success",
            "predicted_grade": predicted_grade,
            "predicted_grade_index": grade_index,
            "confidence": confidence,
            "metrics": symmetry_data,
            "landmarks": landmarks_array.tolist(),
            "inference_mode": MODULE_MODE,
            "movement_asymmetry_ratio": movement_asymmetry,
            "timestamp": datetime.datetime.utcnow().isoformat(),
        }

        await sio.emit("analysis_result", result, room=sid)

        # Persist to Supabase (async fire-and-forget)
        if supabase:
            async def save_to_supabase():
                try:
                    db_record = {k: v for k, v in result.items() if k != "landmarks"}
                    supabase.table("analysis_history").insert(db_record).execute()
                except Exception as e:
                    print(f"Supabase save error: {e}")
            
            import asyncio
            asyncio.create_task(save_to_supabase())

        # Store current landmarks for next frame's movement tracking
        _session_prev_landmarks[sid] = landmarks_array.copy()

        # Check latency budget
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        if elapsed_ms > 150:
            print(f"[LATENCY WARNING] Frame processing took {elapsed_ms:.1f}ms (budget: 150ms)")

    except Exception as e:
        print("Frame error:", e)
