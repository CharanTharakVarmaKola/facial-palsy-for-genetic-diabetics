from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import uvicorn
import os
from ws_handler import sio_app, supabase

app = FastAPI()

# CORS origins from env - comma-separated list
_cors_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000,http://localhost:5173").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["POST", "GET"],
    allow_headers=["Content-Type"],
)

class SessionSummary(BaseModel):
    mean_confidence: float
    max_asymmetry_score: float
    dominant_grade: str
    frame_count: int
    timestamp: str

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/session_summaries")
async def save_session_summary(summary: SessionSummary):
    if supabase:
        try:
            supabase.table("session_summaries").insert(summary.dict()).execute()
        except Exception as e:
            print("Supabase insert error:", e)
    return {"status": "saved"}

# Mount Static Files from frontend/dist
dist_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend", "dist"))
if os.path.exists(dist_path):
    print(f"Serving static files from {dist_path}")
    app.mount("/assets", StaticFiles(directory=os.path.join(dist_path, "assets")), name="assets")
    
    @app.get("/", include_in_schema=False)
    async def serve_index():
        return FileResponse(os.path.join(dist_path, "index.html"))
else:
    print(f"DIST PATH NOT FOUND: {dist_path}")

# Mount Socket.IO app
app.mount("/", sio_app)

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
