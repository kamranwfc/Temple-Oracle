from fastapi import APIRouter, Request, HTTPException
from datetime import datetime
from pydantic import BaseModel
from typing import Optional

from ollama_service import llm_service
from database import db_manager
from constants import CONTEXT_TEMPLATE
  # or move to a shared store

router = APIRouter()

class MessageInput(BaseModel):
    session_id: str
    message: str
    timestamp: Optional[datetime] = None

class ChatResponse(BaseModel):
    replies: list[str]
    reply_count: int
    status: str
    processing_time_ms: int
    optimizations_used: dict
session_vector_stores = {}
@router.post("/chat-old", response_model=ChatResponse)
async def chat_with_agent(request: Request, message_input: MessageInput):
    start_time = datetime.now()
    db = request.app.state.db_manager

    if not message_input.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    session = await db.get_session(message_input.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    context = db.extract_relevant_context(session)
    history = db.get_recent_chat_history(session, limit=6)
    vector_store = session_vector_stores.get(message_input.session_id)

    response = await llm_service.generate_response(
        user_message=message_input.message,
        relevant_context=context,
        chat_history=history,
        vector_store=vector_store
    )

    await db.update_chat_history(
        message_input.session_id,
        {"message": message_input.message, "timestamp": message_input.timestamp or datetime.now()},
        " | ".join(response["replies"])
    )

    duration = (datetime.now() - start_time).total_seconds() * 1000
    return ChatResponse(
        replies=response["replies"],
        reply_count=response["reply_count"],
        status=response["status"],
        processing_time_ms=int(duration),
        optimizations_used={
            "context_size_chars": response.get("context_used", 0),
            "rag_enhanced": response.get("rag_enhanced", False),
            "cached_session": True,
            "single_llm_call": True
        }
    )
