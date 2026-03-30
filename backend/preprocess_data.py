import os
import glob
import cv2
import numpy as np
import h5py
import mediapipe as mp
import logging

# Robust MediaPipe FaceMesh initialization (same pattern as ws_handler.py)
_face_mesh = None

try:
    # Try Tasks API first (mediapipe >= 0.10)
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    
    _MODEL_ASSET = os.path.join(os.path.dirname(__file__), "face_landmarker.task")
    
    if os.path.exists(_MODEL_ASSET):
        base_options = mp_python.BaseOptions(model_asset_path=_MODEL_ASSET)
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        _face_landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        _mp_mode = "tasks"
        
        def detect_landmarks(frame_rgb):
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            result = _face_landmarker.detect(mp_image)
            if not result.face_landmarks:
                return None
            lmks = result.face_landmarks[0][:468]
            return np.array([[lmk.x, lmk.y, lmk.z] for lmk in lmks], dtype=np.float32)
    else:
        raise FileNotFoundError("face_landmarker.task not found")
        
except Exception as e:
    # Fallback: legacy solutions API
    try:
        _mp_face_mesh = mp.solutions.face_mesh
        _face_mesh = _mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.5
        )
        _mp_mode = "legacy"
        
        def detect_landmarks(frame_rgb):
            if _face_mesh is None:
                return None
            results = _face_mesh.process(frame_rgb)
            if not results.multi_face_landmarks:
                return None
            lmks = results.multi_face_landmarks[0].landmark[:468]
            return np.array([[lmk.x, lmk.y, lmk.z] for lmk in lmks], dtype=np.float32)
            
    except Exception as e2:
        raise RuntimeError(f"MediaPipe FaceMesh initialization failed: {e}, {e2}")

try:
    from landmark_analysis import compute_symmetry
except ImportError as e:
    raise ImportError("Failed to import compute_symmetry from landmark_analysis. "
                      "Ensure landmark_analysis.py exists and has no errors.") from e

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

def preprocess():
    data_dir = "data"
    output_path = os.path.join(data_dir, "training_store.h5")
    
    # Check detect_landmarks is available
    try:
        test = detect_landmarks
    except NameError:
        raise RuntimeError("detect_landmarks not available. MediaPipe initialization failed.")

    records = []
    
    # Read Palsy labeled data (grade 1 - 6) -> Label 1
    for grade in range(1, 7):
        grade_dir = os.path.join(data_dir, "palsy", f"grade_{grade}")
        if os.path.exists(grade_dir):
            for ext in ('*.jpg', '*.jpeg', '*.png'):
                for img_path in glob.glob(os.path.join(grade_dir, "**", ext), recursive=True):
                    records.append({
                        "path": img_path,
                        "label": 1,
                        "grade": grade
                    })
                    
    # Read Normal data (FER & FER2013) -> Label 0, Grade 0
    for normal_dir in ["normal_fer", "normal_fer2013"]:
        n_dir = os.path.join(data_dir, normal_dir)
        if os.path.exists(n_dir):
            for ext in ('*.jpg', '*.jpeg', '*.png'):
                for img_path in glob.glob(os.path.join(n_dir, "**", ext), recursive=True):
                    records.append({
                        "path": img_path,
                        "label": 0,
                        "grade": 0
                    })
                    
    if not records:
        logging.error("CRITICAL: No images found in data/palsy/grade_* or data/normal_fer*. "
                      "Run download_data.py and complete manual sorting first.")
        raise FileNotFoundError(
            f"Training data not found. Expected directories:\n"
            f"  - data/palsy/grade_1 through data/palsy/grade_6\n"
            f"  - data/normal_fer/ or data/normal_fer2013/\n"
            f"Run: python download_data.py"
        )

    valid_count = 0
    with h5py.File(output_path, 'w') as f:
        grp = f.create_group("records")
        
        for r in records:
            img_path = r["path"]
            img_bgr = cv2.imread(img_path)
            if img_bgr is None:
                continue
            
            # Check if image is small and needs upscaling
            h, w = img_bgr.shape[:2]
            if h < 100 or w < 100:
                # Upscale small images (e.g., 48x48 -> 192x192)
                scale = max(4, int(200 / min(h, w)))  # At least 4x or enough to reach ~200px
                img_bgr = cv2.resize(img_bgr, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
                logging.debug(f"Upscaled {img_path} from {w}x{h} to {w*scale}x{h*scale}")
            
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            
            try:
                landmarks_array = detect_landmarks(img_rgb)
                if landmarks_array is None:
                    logging.debug(f"Skipping {img_path}: no face detected after upscaling.")
                    continue
                    
                sym_metrics = compute_symmetry(landmarks_array)
                sym_vector = sym_metrics["symmetry_vector"]
                
                ds_grp = grp.create_group(str(valid_count))
                ds_grp.create_dataset("image_path", data=img_path)
                ds_grp.create_dataset("image", data=img_bgr)
                ds_grp.create_dataset("landmarks", data=landmarks_array.flatten())
                ds_grp.create_dataset("symmetry_vector", data=sym_vector)
                ds_grp.create_dataset("label", data=r["label"])
                ds_grp.create_dataset("grade", data=r["grade"])
                
                valid_count += 1
                
                # Log progress every 100 images
                if valid_count % 100 == 0:
                    logging.info(f"Processed {valid_count} valid records...")
                
            except Exception as e:
                logging.error(f"Error processing {img_path}: {e}")
                
    logging.info(f"Created HDF5 store at {output_path} with {valid_count} verified records.")

if __name__ == "__main__":
    preprocess()
