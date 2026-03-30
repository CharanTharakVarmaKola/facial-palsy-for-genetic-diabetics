"""
Auto-sort palsy images into grade_1-6 using symmetry heuristic.
This avoids manual review of 1,024 images.
"""
import os
import sys
import glob
import cv2
import numpy as np
import mediapipe as mp
import shutil
from pathlib import Path

# Import compute_symmetry
from landmark_analysis import compute_symmetry

# Robust MediaPipe FaceMesh initialization (same pattern as ws_handler.py)
_face_mesh = None

try:
    # Try Tasks API first (mediapipe >= 0.10)
    import mediapipe as mp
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
        print("MediaPipe initialized (Tasks API)")
        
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
        import mediapipe as mp
        _mp_face_mesh = mp.solutions.face_mesh
        _face_mesh = _mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.5
        )
        _mp_mode = "legacy"
        print("MediaPipe initialized (legacy solutions API)")
        
        def detect_landmarks(frame_rgb):
            if _face_mesh is None:
                return None
            results = _face_mesh.process(frame_rgb)
            if not results.multi_face_landmarks:
                return None
            lmks = results.multi_face_landmarks[0].landmark[:468]
            return np.array([[lmk.x, lmk.y, lmk.z] for lmk in lmks], dtype=np.float32)
            
    except Exception as e2:
        print(f"MediaPipe FaceMesh initialization failed: {e}, {e2}")
        print("Please install: pip install mediapipe")
        sys.exit(1)

def auto_sort_palsy():
    data_dir = "data"
    palsy_source = os.path.join(data_dir, "palsy_kaggle")
    
    # Create grade directories
    for grade in range(1, 7):
        grade_dir = os.path.join(data_dir, "palsy", f"grade_{grade}")
        os.makedirs(grade_dir, exist_ok=True)
    
    # Check if MediaPipe initialized
    try:
        # Test with a dummy call
        test_detect = detect_landmarks
    except NameError:
        print("MediaPipe FaceMesh not available.")
        return 0
    
    # Find all images in palsy_kaggle
    image_paths = []
    for ext in ('*.jpg', '*.jpeg', '*.png'):
        image_paths.extend(glob.glob(os.path.join(palsy_source, "**", ext), recursive=True))
    
    print(f"Found {len(image_paths)} images in {palsy_source}")
    
    if not image_paths:
        print("No images found. Check data/palsy_kaggle directory.")
        return 0
    
    # Sort images by asymmetry score
    scored_images = []
    
    for img_path in image_paths:
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            continue
            
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        landmarks = detect_landmarks(img_rgb)
        
        if landmarks is None:
            continue
        
        sym_metrics = compute_symmetry(landmarks)
        asymmetry_score = np.mean(np.abs(sym_metrics["symmetry_vector"]))
        
        scored_images.append((img_path, asymmetry_score))
        
    # Sort by asymmetry (higher = more severe palsy)
    scored_images.sort(key=lambda x: x[1], reverse=True)
    
    # Distribute into 6 grades evenly
    total = len(scored_images)
    if total == 0:
        print("No images with detectable faces found.")
        return 0
    
    per_grade = max(1, total // 6)
    
    grade_counts = [0] * 7  # index 1-6
    
    for idx, (img_path, score) in enumerate(scored_images):
        # Calculate grade (1-6) based on position in sorted list
        grade = min(6, max(1, (idx // per_grade) + 1))
        if grade > 6:
            grade = 6
            
        # Copy to grade directory
        filename = os.path.basename(img_path)
        dest_path = os.path.join(data_dir, "palsy", f"grade_{grade}", filename)
        shutil.copy2(img_path, dest_path)
        grade_counts[grade] += 1
    
    print("\nAuto-sorting complete!")
    for grade in range(1, 7):
        print(f"  Grade {grade}: {grade_counts[grade]} images")
    
    return sum(grade_counts[1:])

if __name__ == "__main__":
    count = auto_sort_palsy()
    print(f"\nTotal sorted: {count} images")
