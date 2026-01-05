# main.py

import logging
import subprocess
from datetime import datetime
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from ollama_service import llm_service
from whisper_service import whisper_service
from database import db_manager
from database_2 import db_manager_2
from constants import MODEL_NAME
from services.voice_processor import VoiceProcessor
from endpoints import chat, voice_to_voice, transcribe, sessions ,session_2
from endpoints import rag_pdf  , chat_all_context ,pdf_operations, chat_all_context_2 ,rag_pdf_2
# --- Logging ---
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# --- FastAPI Lifespan ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting API...")

    try:
        logger.info(f"Pulling Ollama model: {MODEL_NAME}")
        subprocess.run(["ollama", "pull", MODEL_NAME], check=True, timeout=800)
        logger.info(f"Model ready: {MODEL_NAME}")
    except Exception as e:
        logger.warning(f"Ollama model setup failed: {e}")

    try:
        whisper_ready = await whisper_service.initialize()
        logger.info("Whisper model ready" if whisper_ready else "Whisper init failed")
    except Exception as e:
        logger.error(f"Whisper init error: {e}")

    try:
        await db_manager.connect()
        app.state.db_manager = db_manager
        logger.info("Connected to MongoDB.")
    except Exception as e:
        logger.critical(f"DB connection failed: {e}")
        raise
    try:
        await db_manager_2.connect()
        app.state.db_manager_2 = db_manager_2
        logger.info(" Connected to 2nd MongoDB.")
    except Exception as e:
        logger.critical(f"DB 2 connection failed: {e}")

    if await llm_service.health_check():
        logger.info("LLM service is healthy")
    if await whisper_service.health_check():
        logger.info("Whisper service is healthy")

    yield

    logger.info("Shutting down API...")
    if hasattr(app.state, 'db_manager'):
        await app.state.db_manager.disconnect()
    logger.info(" Goodbye!")

# --- App Initialization ---
app = FastAPI(
    title="AI Customer Service API",
    version="2.1.0",
    description="Voice interaction, transcription, and knowledge base with LangChain",
    lifespan=lifespan
)

# Add CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Shared processor
voice_processor = VoiceProcessor()

# --- Route Registration ---
app.include_router(chat.router)
app.include_router(voice_to_voice.router)
app.include_router(transcribe.router)
app.include_router(sessions.router)
app.include_router(session_2.router)
# app.include_router(knowledge_base.router)
app.include_router(rag_pdf.router)
app.include_router(rag_pdf_2.router)
# app.include_router(chat_vetorstore.router)
app.include_router(chat_all_context.router)
app.include_router(pdf_operations.router)
app.include_router(chat_all_context_2.router)
# --- Basic Endpoints ---
@app.get("/")
async def root():
    return {
        "message": "AI Customer Service API v2.1",
        "status": "running",
        "features": [
            "Voice-to-Voice Interaction",
            "LangChain Integration",
            "RAG Support",
            "Audio Transcription",
            "Speaker Diarization",
            "Knowledge Base Upload"
        ]
    }

@app.get("/health")
async def health_check(request: Request):
    llm_healthy = await llm_service.health_check()
    whisper_healthy = await whisper_service.health_check()

    db_healthy = False
    if hasattr(request.app.state, 'db_manager'):
        try:
            await request.app.state.db_manager.client.admin.command("ping")
            db_healthy = True
        except Exception as e:
            logger.error(f"DB health check failed: {e}")

    return {
        "status": "healthy" if (llm_healthy and whisper_healthy and db_healthy) else "degraded",
        "llm_service": "up" if llm_healthy else "down",
        "whisper_service": "up" if whisper_healthy else "down",
        "database": "up" if db_healthy else "down",
        "timestamp": datetime.now()
    }

# --- Run Locally ---
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7000)
