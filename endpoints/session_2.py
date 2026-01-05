# endpoints/sessions.py
import logging
from datetime import datetime
from fastapi import APIRouter, Request, HTTPException
from pydantic import BaseModel
from typing import Optional ,Dict

logger = logging.getLogger(__name__)
router = APIRouter()

class SystemInstruction(BaseModel):
    instructions: Optional[str]

class ProfileInfo(BaseModel):
    name: Optional[str] = None
    role: Optional[str] = None
    location: Optional[str] = None

class StartSessionInput(BaseModel):
    session_id: str
    sys_instruction: Optional[dict] = None
    profile_info: Optional[dict] = None
    customer_info: Optional[dict] = None

@router.post("/v2/sessions")
async def start_session(request: Request, session_data: StartSessionInput):
    db = request.app.state.db_manager_2

    existing = await db.get_session(session_data.session_id)

    if existing:
        updated_fields = {}

        if session_data.sys_instruction:
            updated_fields["sys_instruction"] = session_data.sys_instruction
        if session_data.profile_info:
            updated_fields["profile_info"] = session_data.profile_info
        if session_data.customer_info:
            updated_fields["customer_info"] = session_data.customer_info

        await db.update_session_fields(session_data.session_id, updated_fields)
        return {"status": "updated", "session_id": session_data.session_id}

    # If session doesn't exist, create a new one
    session_doc = {
        "_id": session_data.session_id,
        "sys_instruction": session_data.sys_instruction or {},
        "profile_info": session_data.profile_info or {},
        "customer_info": session_data.customer_info or {},
        "chat_history": [],
        "created_at": datetime.now()
    }

    await db.create_session(session_doc)
    return {"status": "created", "session_id": session_data.session_id}
@router.post("/end-session/v2")
async def end_session(request: Request, session_id: str):
    db = request.app.state.db_manager_2
    deleted = await db.delete_session(session_id)
    if deleted:
        return {"status": "deleted", "session_id": session_id}
    raise HTTPException(status_code=404, detail="Session not found")

@router.get("/session/v2/{session_id}")
async def get_session(request: Request, session_id: str):
    db = request.app.state.db_manager_2
    session = await db.get_session(session_id)
    if session:
        return session
    raise HTTPException(status_code=404, detail="Session not found")

@router.get("/sessions/v2/")
async def list_sessions(request: Request):
    db = request.app.state.db_manager_2
    sessions = await db.list_sessions()
    return {"sessions": sessions}
