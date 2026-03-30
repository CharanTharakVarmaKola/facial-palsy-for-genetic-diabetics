import cv2
import os
import glob
import numpy as np
import mediapipe as mp

# Check sample images
print("="*60)
print("CHECKING SAMPLE IMAGES")
print("="*60)

sample_paths = []
for ext in ('*.jpg', '*.png'):
    sample_paths.extend(glob.glob(os.path.join('data/normal_fer/images/images/train/happy', ext))[:3])
    sample_paths.extend(glob.glob(os.path.join('data/palsy/grade_1', ext))[:3])

for path in sample_paths[:6]:
    img = cv2.imread(path)
    if img is not None:
        print(f'{path}:')
        print(f'  Shape: {img.shape}, dtype: {img.dtype}')
        print(f'  Mean pixel: {img.mean():.1f}, min: {img.min()}, max: {img.max()}')
        is_gray = len(img.shape) == 2 or (len(img.shape) == 3 and img.shape[2] == 1)
        print(f'  Grayscale: {is_gray}')
    else:
        print(f'{path}: FAILED TO LOAD')

print("\n" + "="*60)
print("TESTING FACE DETECTION ON SINGLE IMAGE")
print("="*60)

# Test MediaPipe on one image
if sample_paths:
    test_path = sample_paths[0]
    img = cv2.imread(test_path)
    if img is not None:
        print(f"Testing: {test_path}")
        print(f"Image shape: {img.shape}")
        
        # Try to detect face
        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision
            
            model_path = "face_landmarker.task"
            base_options = mp_python.BaseOptions(model_asset_path=model_path)
            options = mp_vision.FaceLandmarkerOptions(
                base_options=base_options,
                num_faces=1,
                min_face_detection_confidence=0.3,  # Lower threshold for test
            )
            detector = mp_vision.FaceLandmarker.create_from_options(options)
            
            # Convert and detect
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
            result = detector.detect(mp_image)
            
            if result.face_landmarks:
                print(f"SUCCESS: Detected {len(result.face_landmarks)} face(s)")
                print(f"Landmarks count: {len(result.face_landmarks[0])}")
            else:
                print("FAILED: No face detected")
                
        except Exception as e:
            print(f"ERROR: {e}")
            import traceback
            traceback.print_exc()
