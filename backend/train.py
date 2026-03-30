import os
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.cuda.amp import autocast, GradScaler
import onnxruntime as ort
import numpy as np

from model import FacialPalsyModel
from dataset import get_dataloader

# RTX 2050 Optimized Settings (4GB VRAM)
BATCH_SIZE = 8  # Reduced from 32 for 4GB VRAM
GRADIENT_ACCUMULATION_STEPS = 4  # Effective batch size = 8 * 4 = 32
NUM_WORKERS = 0  # Windows compatible
USE_AMP = True  # Mixed precision for memory efficiency

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = FacialPalsyModel().to(device)
    
    print(f"Training on: {device}")
    print(f"Batch size: {BATCH_SIZE}, Gradient accumulation: {GRADIENT_ACCUMULATION_STEPS}")
    print(f"Effective batch size: {BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS}")
    print(f"Mixed precision (AMP): {USE_AMP}")
    
    loader = get_dataloader(batch_size=BATCH_SIZE, is_train=True)
    if not loader or len(loader.dataset) == 0:
        print("Data store empty or missing. Cannot train.")
        return

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = GradScaler() if USE_AMP else None
    
    best_val_loss = float('inf')
    
    for epoch in range(1, 51):
        if epoch <= 5:
            for param in model.efficientnet.parameters():
                param.requires_grad = False
        else:
            for param in model.efficientnet.parameters():
                param.requires_grad = True
                
        # Re-initialize optimizer and scheduler as specifically requested after freeze state set
        optimizer = AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10)
        
        model.train()
        train_loss_sum = 0.0
        total_train = 0
        optimizer.zero_grad()
        
        for batch_idx, (imgs, lmks, labels) in enumerate(loader):
            imgs, lmks, labels = imgs.to(device), lmks.to(device), labels.to(device)
            
            # Mixed precision forward
            if USE_AMP:
                with autocast():
                    logits = model(imgs, lmks)
                    loss = criterion(logits, labels) / GRADIENT_ACCUMULATION_STEPS
            else:
                logits = model(imgs, lmks)
                loss = criterion(logits, labels) / GRADIENT_ACCUMULATION_STEPS
            
            # Backward with gradient accumulation
            if USE_AMP:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            
            # Update weights after accumulating gradients
            if (batch_idx + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
                if USE_AMP:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                optimizer.zero_grad()
                scheduler.step()
            
            train_loss_sum += loss.item() * len(labels) * GRADIENT_ACCUMULATION_STEPS
            total_train += len(labels)
        train_loss = train_loss_sum / max(1, total_train)
        
        # Validation (no AMP needed, small batch)
        model.eval()
        val_loss_sum = 0.0
        correct = 0
        total_val = 0
        with torch.no_grad():
            for imgs, lmks, labels in loader:
                imgs, lmks, labels = imgs.to(device), lmks.to(device), labels.to(device)
                logits = model(imgs, lmks)
                loss = criterion(logits, labels)
                
                val_loss_sum += loss.item() * len(labels)
                preds = torch.argmax(logits, dim=1)
                correct += (preds == labels).sum().item()
                total_val += len(labels)
                
        val_loss = val_loss_sum / max(1, total_val)
        val_acc = correct / max(1, total_val)
        
        print(f"Epoch {epoch} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Accuracy: {val_acc:.4f}", flush=True)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "best_checkpoint.pt")
            
    print("Training loop completed. Loading best_checkpoint.pt for ONNX export...")
    if os.path.exists("best_checkpoint.pt"):
        model.load_state_dict(torch.load("best_checkpoint.pt", map_location=device))
    
    model.eval()
    dummy_img = torch.randn(1, 3, 380, 380).to(device)
    dummy_lmk = torch.randn(1, 1404).to(device)
    
    torch.onnx.export(
        model,
        (dummy_img, dummy_lmk),
        "best_model.onnx",
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["image", "landmarks"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch_size"}, "landmarks": {0: "batch_size"}, "logits": {0: "batch_size"}}
    )
    
    ort_session = ort.InferenceSession("best_model.onnx")
    ort_inputs = {
        ort_session.get_inputs()[0].name: dummy_img.cpu().numpy(),
        ort_session.get_inputs()[1].name: dummy_lmk.cpu().numpy()
    }
    ort_outs = ort_session.run(None, ort_inputs)
    
    with torch.no_grad():
        torch_outs = model(dummy_img, dummy_lmk).cpu().numpy()
        
    diff = np.max(np.abs(torch_outs - ort_outs[0]))
    assert diff < 1e-5, f"ONNX validation failed: difference {diff} >= 1e-5"
    print("ONNX VALIDATION PASSED")

if __name__ == "__main__":
    train()
