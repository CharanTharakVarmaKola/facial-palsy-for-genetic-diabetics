"""
Download training data from external storage if not present.
Place training_store.h5 in your Google Drive / S3 and update the URL below.
"""
import os
import urllib.request
import sys

DATA_URL = os.getenv("TRAINING_DATA_URL", "")  # Set this in GitHub Secrets or .env
DATA_PATH = "backend/data/training_store.h5"

def download_data():
    if os.path.exists(DATA_PATH):
        print(f"Training data already exists: {DATA_PATH}")
        return
    
    if not DATA_URL:
        print("ERROR: TRAINING_DATA_URL not set.")
        print("Options:")
        print("1. Set TRAINING_DATA_URL in .env with a direct download link")
        print("2. Manually place training_store.h5 in backend/data/")
        print("3. Run: python preprocess_data.py (regenerates from raw images)")
        sys.exit(1)
    
    print(f"Downloading training data from {DATA_URL}...")
    os.makedirs("backend/data", exist_ok=True)
    urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    print(f"Downloaded to {DATA_PATH}")

if __name__ == "__main__":
    download_data()
