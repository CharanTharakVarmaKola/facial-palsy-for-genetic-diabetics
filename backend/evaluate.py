import sys
import os
import h5py
import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix
from scipy.stats import pearsonr
import onnxruntime as ort

def run_evaluation():
    store_path = "data/training_store.h5"
    if not os.path.exists(store_path):
        print("HDF5 STORE NOT FOUND")
        sys.exit(1)
        
    model_path = "best_model.onnx"
    # Fallback to .env checking for cross-platform robustness
    if not os.path.exists(model_path) and os.getenv("MODEL_CHECKPOINT_PATH"):
        m_env = os.getenv("MODEL_CHECKPOINT_PATH")
        if "/" in m_env:
            m_env = m_env.split("/")[-1]
        model_path = m_env
        
    if not os.path.exists(model_path):
        print(f"Model file {model_path} not found.")
        sys.exit(1)
        
    session = ort.InferenceSession(model_path)
    
    y_true, y_pred, y_probs = [], [], []
    symmetry_scores = []
    
    with h5py.File(store_path, 'r') as f:
        records_grp = f.get("records")
        if not records_grp or len(records_grp.keys()) == 0:
            print("No records found to evaluate.")
            sys.exit(0)
            
        for key in records_grp.keys():
            grp = records_grp[key]
            lbl = int(grp["label"][()])
            lmk = grp["landmarks"][:]
            sym = grp["symmetry_vector"][:]
            sym_mean = float(np.mean(sym))
            
            img = grp["image"][:]
            img_resize = cv2.resize(img, (380, 380), interpolation=cv2.INTER_LINEAR)
            img_float = img_resize.astype(np.float32) / 255.0
            
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            img_norm = (img_float - mean) / std
            
            img_t = np.transpose(img_norm, (2, 0, 1))
            
            inp = {
                session.get_inputs()[0].name: np.expand_dims(img_t, 0),
                session.get_inputs()[1].name: np.expand_dims(lmk, 0)
            }
            out = session.run(None, inp)[0][0]
            
            probs = np.exp(out - np.max(out))
            probs = probs / np.sum(probs)
            
            y_true.append(lbl)
            y_pred.append(int(np.argmax(probs)))
            y_probs.append(probs)
            symmetry_scores.append(sym_mean)
            
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_probs = np.array(y_probs)
    symmetry_scores = np.array(symmetry_scores)
    
    if len(y_true) == 0:
        print("Empty array parsed.")
        sys.exit(0)
        
    acc = accuracy_score(y_true, y_pred)
    print(f"Overall Accuracy: {acc:.4f}")
    
    print(f"Macro Precision: {precision_score(y_true, y_pred, average='macro', zero_division=0):.4f}")
    print(f"Macro Recall: {recall_score(y_true, y_pred, average='macro', zero_division=0):.4f}")
    print(f"Macro F1: {f1_score(y_true, y_pred, average='macro', zero_division=0):.4f}")
    
    if len(np.unique(y_true)) > 1:
        # Map 7 classes properly via padding if predicting restricted classes locally
        full_probs = np.zeros((len(y_probs), 7))
        full_probs[:, :y_probs.shape[1]] = y_probs
        auc = roc_auc_score(y_true, full_probs, multi_class='ovr', labels=list(range(7)))
        print(f"Per-class AUC-ROC: {auc:.4f}")
        
    n = len(y_true)
    boot_accs = []
    for _ in range(10000):
        idx = np.random.randint(0, n, n)
        boot_accs.append(accuracy_score(y_true[idx], y_pred[idx]))
    alpha = 0.95
    lower = np.percentile(boot_accs, ((1.0-alpha)/2.0)*100)
    upper = np.percentile(boot_accs, (alpha+((1.0-alpha)/2.0))*100)
    print(f"Bootstrap 95% CI Test Accuracy: {np.mean(boot_accs):.4f} [{lower:.4f}, {upper:.4f}]")
    
    if np.std(symmetry_scores) > 0 and np.std(y_true) > 0:
        corr, _ = pearsonr(symmetry_scores, y_true)
        print(f"Pearson Correlation (Symmetry vs HB Grade): {corr:.4f}")

    print("\nClassification Report:\n", classification_report(y_true, y_pred, zero_division=0))
    
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10,8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title("Confusion Matrix")
    plt.savefig("evaluate_confusion_matrix.png")

if __name__ == "__main__":
    run_evaluation()
