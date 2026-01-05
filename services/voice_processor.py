# services/voice_processor.py
import os
import io
import asyncio
import tempfile
import logging
from concurrent.futures import ThreadPoolExecutor

import faster_whisper
import numpy as np
import soundfile as sf
from pydub import AudioSegment
from scipy import signal
import edge_tts
import unicodedata

logger = logging.getLogger(__name__)

def clean_text_for_header(text: str) -> str:
    if not text:
        return ""
    cleaned_text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('ascii')
    return ' '.join(cleaned_text.split())

class VoiceProcessor:
    def __init__(self, whisper_model: str = "base", max_workers: int = 4):
        self.whisper_model = faster_whisper.WhisperModel(whisper_model)
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self.tts_voice = "en-AU-NatashaNeural"
        logger.info(f"Voice processor initialized with Whisper '{whisper_model}'")

    def _transcribe_sync(self, file_path: str) -> str:
        try:
            audio_array, sample_rate = sf.read(file_path, dtype='float32')
            if sample_rate != 16000:
                num_samples = int(len(audio_array) * 16000 / sample_rate)
                audio_array = signal.resample(audio_array, num_samples).astype(np.float32)

            segments, _ = self.whisper_model.transcribe(
                audio_array,
                language="en",
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=500)
            )
            text = " ".join(segment.text for segment in segments).strip()
            logger.info(f"Transcription result: '{text[:100]}...'")
            return text
        except Exception as e:
            logger.error(f"Sync transcription error: {e}")
            return ""

    async def transcribe_audio(self, audio_data: bytes) -> str:
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
            tmp_file.write(audio_data)
            tmp_file_path = tmp_file.name
        try:
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(self.executor, self._transcribe_sync, tmp_file_path)
        finally:
            if os.path.exists(tmp_file_path):
                os.unlink(tmp_file_path)

    async def text_to_speech(self, text: str) -> bytes:
        if not text.strip():
            return b""
        cleaned_text = clean_text_for_header(text)
        if not cleaned_text:
            return b""
        try:
            communicate = edge_tts.Communicate(cleaned_text, voice=self.tts_voice)
            audio_stream = communicate.stream()
            audio_data = b""
            async for chunk in audio_stream:
                if chunk["type"] == "audio":
                    audio_data += chunk["data"]
            if not audio_data:
                return b""
            audio_segment = AudioSegment.from_file(io.BytesIO(audio_data), format="mp3")
            audio_segment = audio_segment.set_frame_rate(16000).set_channels(1)
            output_wav = io.BytesIO()
            audio_segment.export(output_wav, format="wav")
            return output_wav.getvalue()
        except Exception as e:
            logger.error(f"TTS error: {e}")
            return b""
