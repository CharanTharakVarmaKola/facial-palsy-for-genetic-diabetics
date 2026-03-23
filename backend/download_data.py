import os
import tempfile
import cv2
import yt_dlp
import mediapipe as mp
from dotenv import load_dotenv

# Ensure credentials are read from root before anything else
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

from kaggle.api.kaggle_api_extended import KaggleApi

def extract_youtube_frames(url_file_path):
    if not os.path.exists(url_file_path):
        print(f"File {url_file_path} not found. Skipping YouTube extraction.")
        return
        
    out_dir = os.path.join('data', 'palsy_youtube', 'grade_unknown')
    os.makedirs(out_dir, exist_ok=True)
    
    with open(url_file_path, 'r') as f:
        urls = [line.strip() for line in f if line.strip()]
        
    if not urls:
        print("No URLs found in the text file.")
        return
        
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1)
    
    with tempfile.TemporaryDirectory() as tmpdirname:
        for idx, url in enumerate(urls):
            print(f"Processing YouTube URL: {url}")
            ydl_opts = {
                'format': 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best',
                'outtmpl': os.path.join(tmpdirname, f'video_{idx}.%(ext)s'),
                'quiet': True,
                'no_warnings': True
            }
            try:
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    info = ydl.extract_info(url, download=True)
                    video_path = ydl.prepare_filename(info)
            except Exception as e:
                print(f"Error downloading {url}: {e}")
                continue
                
            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps <= 0: fps = 30
            
            frame_count = 0
            saved_count = 0
            
            while True:
                ret, frame = cap.read()
                if not ret: break
                
                # One frame every 10 seconds
                if frame_count % int(10 * fps) == 0:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = face_mesh.process(frame_rgb)
                    if results.multi_face_landmarks:
                        out_path = os.path.join(out_dir, f"yt_{idx}_frame_{frame_count}.jpg")
                        cv2.imwrite(out_path, frame)
                        saved_count += 1
                        
                frame_count += 1
                
            cap.release()
            print(f"Saved {saved_count} frames from {url}")

def download_data():
    api = KaggleApi()
    try:
        api.authenticate()
    except Exception as e:
        print("Kaggle authentication failed. Check .env")
        return
        
    datasets = [
        ("kaitavmehta/facial-droop-and-facial-paralysis-image", os.path.join("data", "palsy_kaggle")),
        ("jonathanoheix/face-expression-recognition-dataset", os.path.join("data", "normal_fer")),
        ("msambare/fer2013", os.path.join("data", "normal_fer2013"))
    ]
    
    for slug, path in datasets:
        os.makedirs(path, exist_ok=True)
        print(f"Downloading {slug} into {path}...")
        try:
            api.dataset_download_files(slug, path=path, unzip=True)
            print("Done.")
        except Exception as e:
            print(f"Error downloading {slug}: {e}")
            
    # Extract YouTube frames
    url_file_path = os.path.join("data", "youtube_palsy_urls.txt")
    extract_youtube_frames(url_file_path)
    
    print("\n" + "="*80)
    print("DOWNLOAD COMPLETE.")
    print("MANUAL REVIEW INSTRUCTIONS:")
    print("1. Manually review data/palsy_youtube and data/palsy_kaggle.")
    print("2. Move images into data/palsy/grade_1 through data/palsy/grade_6 subdirectories based on visual inspection of severity.")
    print("3. Once complete, run preprocess_data.py to aggregate findings.")
    print("="*80 + "\n")

if __name__ == "__main__":
    download_data()
