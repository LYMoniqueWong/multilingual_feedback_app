from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from analyze import (
    analyze_text_payload,
    analyze_audio_bytes_payload,
)

app = FastAPI(title="Multilingual Feedback API", version="2.0")

# Allow local frontend dev server to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:5174",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TextRequest(BaseModel):
    text: str

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/analyze-text")
def analyze_text(req: TextRequest):
    return analyze_text_payload(req.text)

@app.post("/analyze-audio")
async def analyze_audio(file: UploadFile = File(...), model_size: str = "base"):
    audio_bytes = await file.read()
    return analyze_audio_bytes_payload(audio_bytes, model_size=model_size)
