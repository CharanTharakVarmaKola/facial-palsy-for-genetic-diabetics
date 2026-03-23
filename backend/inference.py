import os
import cv2
import numpy as np
import onnxruntime as ort

# Load ONNX session at startup
model_path = os.getenv("MODEL_CHECKPOINT_PATH", "data/model.onnx")
try:
    if os.path.exists(model_path):
        ort_session = ort.InferenceSession(model_path)
    else:
        ort_session = None
except Exception as e:
    ort_session = None

def run_inference(frame_rgb, landmarks_flat):
    # Resize and normalize ImageNet
    frame_resized = cv2.resize(frame_rgb, (380, 380), interpolation=cv2.INTER_LINEAR)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    
    img_float = frame_resized.astype(np.float32) / 255.0
    img_norm = (img_float - mean) / std
    
    # NCHW format
    img_chw = np.transpose(img_norm, (2, 0, 1))
    img_tensor = np.expand_dims(img_chw, axis=0)
    
    # Prepare landmarks
    lmk_tensor = np.expand_dims(landmarks_flat, axis=0)
    
    if ort_session is None:
        return 0, 0.0
        
    try:
        inputs = ort_session.get_inputs()
        img_name = inputs[0].name
        lmk_name = inputs[1].name
        
        ort_inputs = {img_name: img_tensor, lmk_name: lmk_tensor}
        ort_outs = ort_session.run(None, ort_inputs)
        
        # Softmax
        logits = ort_outs[0][0]
        exp_logits = np.exp(logits - np.max(logits))
        probs = exp_logits / np.sum(exp_logits)
        
        grade_index = int(np.argmax(probs))
        confidence = float(probs[grade_index])
        
        return grade_index, confidence
    except Exception as e:
        print("Inference error:", e)
        return 0, 0.0
