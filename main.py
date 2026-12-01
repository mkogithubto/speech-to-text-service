from fastapi import FastAPI, UploadFile, File, HTTPException
from faster_whisper import WhisperModel
import shutil
import tempfile
import os

app = FastAPI(title="Speech-to-Text Service")

# Runs on CPU using reduced memory. The model downloads the first time it starts.
model = WhisperModel("base", device="cpu", compute_type="int8")


@app.get("/health")
def health_check():
    return {"status": "Speech-to-text service is running"}


@app.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No audio file provided")

    temp_path = None

    try:
        suffix = os.path.splitext(file.filename)[1] or ".wav"

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_path = temp_file.name
            shutil.copyfileobj(file.file, temp_file)

        segments, info = model.transcribe(temp_path)

        text = " ".join(segment.text.strip() for segment in segments).strip()

        return {
            "transcribedText": text,
            "language": info.language,
            "languageProbability": info.language_probability
        }

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)