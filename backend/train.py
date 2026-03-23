import os
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
import onnxruntime as ort
import numpy as np

from model import FacialPalsyModel
from dataset import get_dataloader

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = FacialPalsyModel().to(device)
    
    loader = get_dataloader(batch_size=32, is_train=True)
    if not loader or len(loader.dataset) == 0:
        print("Data store empty or missing. Cannot train.")
        return

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    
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
        
        for imgs, lmks, labels in loader:
            imgs, lmks, labels = imgs.to(device), lmks.to(device), labels.to(device)
            optimizer.zero_grad()
            
            logits = model(imgs, lmks)
            loss = criterion(logits, labels)
            
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss_sum += loss.item() * len(labels)
            total_train += len(labels)
            
        scheduler.step()
        train_loss = train_loss_sum / max(1, total_train)
        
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
