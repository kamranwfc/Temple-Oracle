import os
import asyncio
import tempfile
import aiohttp
import aiofiles
from typing import Optional
from faster_whisper import WhisperModel
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class WhisperService:
    def __init__(self, model_size: str = "large-v3", device: str = "auto"):
        """
        Initialize WhisperService with faster-whisper
        
        Args:
            model_size: Model size (tiny, base, small, medium, large-v1, large-v2, large-v3)
            device: Device to use ("cpu", "cuda", "auto")
        """
        self.model_size = model_size
        self.device = device
        self.model = None
        self._model_loaded = False
        
        # Supported audio formats
        self.supported_formats = {'.mp3', '.wav', '.m4a', '.flac', '.ogg', '.webm', '.mp4'}
    
    async def initialize(self):
        """Initialize and load the Whisper model - call this at startup"""
        if self._model_loaded:
            return True
            
        try:
            logger.info(f" Initializing Whisper model: {self.model_size}")
            # Run model loading in thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            self.model = await loop.run_in_executor(
                None, 
                lambda: WhisperModel(
                    self.model_size, 
                    device=self.device,
                    compute_type="float16" if self.device != "cpu" else "int8",
                    download_root=None,  # Use default cache directory
                    local_files_only=False  # Allow downloading if not found
                )
            )
            self._model_loaded = True
            logger.info(f" Whisper model initialized successfully: {self.model_size}")
            return True
        except Exception as e:
            logger.error(f" Failed to initialize Whisper model: {e}")
            return False
        
    async def _load_model(self):
        """Load the Whisper model asynchronously - kept for backward compatibility"""
        if not self._model_loaded:
            logger.warning(" Whisper model not initialized at startup, loading now...")
            return await self.initialize()
        return True
    
    async def download_audio(self, url: str, temp_dir: str) -> str:
        """
        Download audio file from URL
        
        Args:
            url: Audio file URL
            temp_dir: Temporary directory path
            
        Returns:
            Path to downloaded file
        """
        try:
            logger.info(f"Downloading audio from: {url}")
            
            async with aiohttp.ClientSession() as session:
                async with session.get(url) as response:
                    if response.status != 200:
                        raise Exception(f"Failed to download audio: HTTP {response.status}")
                    
                    # Get file extension from URL or content-type
                    content_type = response.headers.get('content-type', '')
                    if 'audio/mpeg' in content_type or 'audio/mp3' in content_type:
                        ext = '.mp3'
                    elif 'audio/wav' in content_type:
                        ext = '.wav'
                    elif 'audio/mp4' in content_type or 'audio/m4a' in content_type:
                        ext = '.m4a'
                    elif 'audio/ogg' in content_type:
                        ext = '.ogg'
                    elif 'audio/flac' in content_type:
                        ext = '.flac'
                    else:
                        # Try to get extension from URL
                        ext = Path(url).suffix.lower()
                        if ext not in self.supported_formats:
                            ext = '.mp3'  # Default fallback
                    
                    # Create temporary file
                    temp_file = os.path.join(temp_dir, f"audio_{asyncio.current_task().get_name()}{ext}")
                    
                    # Write audio data to file
                    async with aiofiles.open(temp_file, 'wb') as f:
                        async for chunk in response.content.iter_chunked(8192):
                            await f.write(chunk)
                    
                    logger.info(f" Audio downloaded: {temp_file}")
                    return temp_file
                    
        except Exception as e:
            logger.error(f" Failed to download audio: {e}")
            raise
    
    async def transcribe_audio(self, audio_path: str) -> str:
        """
        Transcribe audio file to text
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Transcribed text
        """
        try:
            # Ensure model is loaded
            await self._load_model()
            
            logger.info(f"Transcribing audio: {audio_path}")
            
            # Run transcription in thread pool
            loop = asyncio.get_event_loop()
            segments, info = await loop.run_in_executor(
                None,
                lambda: self.model.transcribe(
                    audio_path,
                    beam_size=5,
                    language=None,  # Auto-detect language
                    task="transcribe",
                    vad_filter=True,  # Voice activity detection
                    vad_parameters=dict(min_silence_duration_ms=500)
                )
            )
            
            # Extract text from segments
            transcription_parts = []
            for segment in segments:
                transcription_parts.append(segment.text.strip())
            
            transcription = " ".join(transcription_parts).strip()
            
            logger.info(f" Transcription completed. Length: {len(transcription)} characters")
            logger.info(f"Language detected: {info.language} (confidence: {info.language_probability:.2f})")
            
            return transcription
            
        except Exception as e:
            logger.error(f" Transcription failed: {e}")
            raise
    
    async def transcribe_from_url(self, audio_url: str) -> str:
        """
        Download and transcribe audio from URL
        
        Args:
            audio_url: URL of audio file
            
        Returns:
            Transcribed text
        """
        temp_dir = None
        temp_file = None
        
        try:
            # Create temporary directory
            temp_dir = tempfile.mkdtemp(prefix="whisper_")
            
            # Download audio
            temp_file = await self.download_audio(audio_url, temp_dir)
            
            # Transcribe audio
            transcription = await self.transcribe_audio(temp_file)
            
            return transcription
            
        except Exception as e:
            logger.error(f" Failed to transcribe from URL: {e}")
            raise
            
        finally:
            # Cleanup temporary files
            if temp_file and os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                    logger.info(f" Cleaned up temp file: {temp_file}")
                except Exception as e:
                    logger.warning(f" Failed to cleanup temp file: {e}")
            
            if temp_dir and os.path.exists(temp_dir):
                try:
                    os.rmdir(temp_dir)
                    logger.info(f" Cleaned up temp directory: {temp_dir}")
                except Exception as e:
                    logger.warning(f" Failed to cleanup temp directory: {e}")
    
    async def health_check(self) -> bool:
        """Check if the service is healthy"""
        try:
            return self._model_loaded and self.model is not None
        except Exception as e:
            logger.error(f" Whisper service health check failed: {e}")
            return False

# Global instance
whisper_service = WhisperService()