# utils/audio_utils.py

import io
import unicodedata
from fastapi import UploadFile, HTTPException
from pydub import AudioSegment
import logging

logger = logging.getLogger(__name__)

def clean_text_for_header(text: str) -> str:
    if not text:
        return ""
    cleaned_text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('ascii')
    return ' '.join(cleaned_text.split())

async def validate_audio_file(audio: UploadFile) -> bytes:
    SUPPORTED_FORMATS = {'.wav', '.mp3', '.m4a', '.flac', '.ogg', '.webm'}
    if not any(audio.filename.lower().endswith(fmt) for fmt in SUPPORTED_FORMATS):
        raise HTTPException(status_code=400, detail="Unsupported audio format.")
    
    audio_data = await audio.read()
    if not audio_data or len(audio_data) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Audio file is empty or too large (max 10MB).")
    
    return audio_data

async def convert_to_wav(audio_data: bytes, original_format: str) -> bytes:
    try:
        audio_segment = AudioSegment.from_file(io.BytesIO(audio_data), format=original_format)
        audio_segment = audio_segment.set_frame_rate(16000).set_channels(1)
        output_wav = io.BytesIO()
        audio_segment.export(output_wav, format="wav")
        return output_wav.getvalue()
    except Exception as e:
        logger.error(f"Audio conversion error: {e}")
        raise HTTPException(status_code=400, detail="Failed to convert audio to WAV.")
