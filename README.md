# Facial Palsy Detection for Genetic Diabetes

This repository contains the full source code for a production-grade, real-time facial palsy detection system. The system uses a complete Python PyTorch backend running a custom EfficientNet-B4 + MLP dual-stream inference pipeline alongside a React-based frontend using WebRTC for real-time WebSocket analysis.

## Architecture & Features
- **Frontend**: React 18, Vite, Socket.IO, Canvas API overlay for live 468-point 3D landmark rendering, symmetry heatmaps, and a Recharts real-time dashboard. Features a premium glassmorphic UI with dynamic coloring mapped to asymmetry magnitudes. 
- **Backend**: FastAPI alongside Socket.IO for sub-150ms bidirectional frame processing. Parses frames via OpenCV and MediaPipe FaceMesh to extract highly uniform cropped face data.
- **Machine Learning**: Custom PyTorch Lightning implementation with Albumentations. Uses a pre-trained EfficientNet-B4 to extract image spatial features and a custom MLP handling geometric node features. Fuses both representations into a classification head delivering 7 discrete House-Brackmann scores. Uses Stratified splits, Cosine Annealing, and on-the-fly ONNX conversion.

## Execution Order
As required, the system requires executing the components in order:
1. `cd backend && python download_data.py`
2. `python preprocess_data.py`
3. `python train.py`
4. `python evaluate.py`
5. `cd .. && docker-compose up --build -d`

Ensure variables inside the root `.env` are configured.

### Clone
'git clone https://github.com/CharanTharakVarmaKola/facial-palsy-for-genetic-diabetics.git'

### Setup .env from GitHub Actions (or manually copy your .env)
'cd facial-palsy-for-genetic-diabetics'

### Option A: Regenerate training data (recommended)
'python backend/preprocess_data.py'

### Option B: Copy your local training_store.h5 manually
'cp /path/to/your/training_store.h5 backend/data/'

### Run
'.\start.bat'
