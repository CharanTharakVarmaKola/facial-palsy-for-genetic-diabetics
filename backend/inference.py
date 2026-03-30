import os
import cv2
import numpy as np
import torch
import onnxruntime as ort
from model import FacialPalsyModel

# Module mode detection at load time - NEVER raises exception
MODULE_MODE = 'symmetry'  # Default fallback
ort_session = None
torch_model = None
device = None

# Check for ONNX model
_model_path = os.getenv("MODEL_CHECKPOINT_PATH", "best_model.onnx")
_possible_paths = [_model_path, "best_model.onnx", "data/model.onnx", "data/best_model.onnx"]

for p in _possible_paths:
    if os.path.exists(p):
        try:
            ort_session = ort.InferenceSession(p)
            MODULE_MODE = 'neural'
            print(f"[INFERENCE] Loaded ONNX model from {p}")
            print(f"[INFERENCE] MODULE_MODE = {MODULE_MODE}")
            break
        except Exception as e:
            print(f"[INFERENCE] Failed to load ONNX from {p}: {e}")
            continue

# If no ONNX, try PyTorch as backup for neural mode
if ort_session is None:
    _pt_paths = ["best_checkpoint.pt", "data/best_checkpoint.pt"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for p in _pt_paths:
        if os.path.exists(p):
            try:
                torch_model = FacialPalsyModel().to(device)
                torch_model.load_state_dict(torch.load(p, map_location=device))
                torch_model.eval()
                MODULE_MODE = 'neural'
                print(f"[INFERENCE] Loaded Torch model from {p}")
                print(f"[INFERENCE] MODULE_MODE = {MODULE_MODE}")
                break
            except Exception as e:
                print(f"[INFERENCE] Failed to load Torch from {p}: {e}")
                torch_model = None

# Print final mode
print(f"[INFERENCE] ACTIVE MODULE_MODE = {MODULE_MODE}")


def _symmetry_to_grade(symmetry_score: float) -> int:
    """Convert symmetry score to House-Brackmann grade using threshold map."""
    if symmetry_score < 0.05:
        return 0
    elif symmetry_score < 0.15:
        return 1
    elif symmetry_score < 0.25:
        return 2
    elif symmetry_score < 0.35:
        return 3
    elif symmetry_score < 0.45:
        return 4
    elif symmetry_score < 0.60:
        return 5
    else:
        return 6


def _symmetry_confidence(symmetry_score: float) -> float:
    """Compute confidence from symmetry score, clamped to 0.0-1.0."""
    confidence = 1.0 - (symmetry_score / 0.80)
    return float(np.clip(confidence, 0.0, 1.0))


def run_inference(frame_rgb_380x380, landmark_vector_1404, symmetry_dict=None):
    """
    Run inference with dual-mode support.
    
    Args:
        frame_rgb_380x380: RGB frame (will be resized to 380x380 if needed)
        landmark_vector_1404: Flattened landmark vector
        symmetry_dict: Dict with 'symmetry_score' key (required for symmetry mode)
    
    Returns:
        tuple: (predicted_grade: int, confidence: float)
    """
    global MODULE_MODE, ort_session, torch_model, device
    
    # NEURAL MODE: Use ONNX or PyTorch
    if MODULE_MODE == 'neural':
        # Resize and normalize ImageNet
        if frame_rgb_380x380.shape[:2] != (380, 380):
            frame_resized = cv2.resize(frame_rgb_380x380, (380, 380), interpolation=cv2.INTER_LINEAR)
        else:
            frame_resized = frame_rgb_380x380
            
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        
        img_float = frame_resized.astype(np.float32) / 255.0
        img_norm = (img_float - mean) / std
        
        # NCHW format
        img_chw = np.transpose(img_norm, (2, 0, 1))
        img_tensor_np = np.expand_dims(img_chw, axis=0)  # [1, 3, 380, 380]
        
        # Ensure landmark vector is correct shape
        lmk_flat = np.array(landmark_vector_1404).flatten()
        if lmk_flat.shape[0] != 1404:
            raise ValueError(f"Landmark vector must have 1404 elements, got {lmk_flat.shape[0]}")
        lmk_tensor_np = np.expand_dims(lmk_flat, axis=0)  # [1, 1404]
        
        probs = None
        
        # Try ONNX first
        if ort_session is not None:
            try:
                inputs = ort_session.get_inputs()
                img_name = inputs[0].name
                lmk_name = inputs[1].name
                ort_inputs = {img_name: img_tensor_np, lmk_name: lmk_tensor_np}
                ort_outs = ort_session.run(None, ort_inputs)
                logits = ort_outs[0][0]
                exp_logits = np.exp(logits - np.max(logits))
                probs = exp_logits / np.sum(exp_logits)
            except Exception as e:
                print(f"[INFERENCE] ONNX error: {e}")
        
        # Fallback to Torch
        if probs is None and torch_model is not None:
            try:
                with torch.no_grad():
                    img_t = torch.from_numpy(img_tensor_np).to(device)
                    lmk_t = torch.from_numpy(lmk_tensor_np).to(device)
                    logits = torch_model(img_t, lmk_t).cpu().numpy()[0]
                    exp_logits = np.exp(logits - np.max(logits))
                    probs = exp_logits / np.sum(exp_logits)
            except Exception as e:
                print(f"[INFERENCE] Torch error: {e}")
        
        if probs is not None:
            grade_index = int(np.argmax(probs))
            confidence = float(probs[grade_index])
            return grade_index, confidence
        else:
            # Neural failed, fall back to symmetry
            print("[INFERENCE] Neural inference failed, falling back to symmetry")
            if symmetry_dict is None or 'symmetry_score' not in symmetry_dict:
                raise RuntimeError("Neural inference failed and no symmetry_dict provided for fallback")
            score = symmetry_dict.get('symmetry_score', 0.0)
            return _symmetry_to_grade(score), _symmetry_confidence(score)
    
    # SYMMETRY MODE: Use threshold-based classification
    else:
        if symmetry_dict is None or 'symmetry_score' not in symmetry_dict:
            raise RuntimeError("symmetry_dict with 'symmetry_score' required for symmetry mode inference")
        
        score = symmetry_dict.get('symmetry_score', 0.0)
        
        # Optional: Apply movement asymmetry modifier if available
        movement_modifier = 0
        if symmetry_dict and 'movement_asymmetry_ratio' in symmetry_dict:
            movement = symmetry_dict['movement_asymmetry_ratio']
            if isinstance(movement, dict) and 'oral' in movement:
                oral_asym = movement['oral']
                if oral_asym > 0.4:
                    movement_modifier = 1
        
        grade = _symmetry_to_grade(score)
        grade = min(6, grade + movement_modifier)  # Clamp to max grade 6
        
        confidence = _symmetry_confidence(score)
        
        return grade, confidence
