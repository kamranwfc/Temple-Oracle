from fastapi import APIRouter, Request, HTTPException
from pydantic import BaseModel
from datetime import datetime
from typing import Optional, List, Dict
import json
import re

from ollama_service import llm_service
from database import db_manager
from services.whisper_service import whisper_service
router = APIRouter()

DIARIZATION_PROMPT = """
Please analyze this audio conversation and provide a diarized transcript.

Instructions:
1. Transcribe all speech accurately.
2. Identify different speakers and label them as 'Assistant' or 'User':
   - 'Assistant' initiates the interaction, offers help, or provides information (e.g., a customer service representative).
   - 'User' asks questions, seeks assistance, or responds to the assistant (e.g., a customer placing an order).
3. Return the result as a JSON array of objects in chronological order.
4. Each object must have a single key-value pair: the key is either 'Assistant' or 'User', and the value is their spoken dialogue.
5. Correct transcription errors, such as 'at the rate' or 'at' in email addresses to '@' (e.g., 'randall.thomas at gmail.com' should be 'randall.thomas@gmail.com').
6. If distinguishing speakers is unclear, use context clues (e.g., questions vs. answers, greetings, or confirmations) to make an informed guess.
7. Return ONLY the JSON array with no additional text, explanations, or markdown (e.g., no ```json, no ```, no narrative like 'Here is the JSON', no trailing text).
8. CRITICAL: Do NOT include any text outside the JSON array. Non-JSON output will cause parsing errors.

Example input transcription:
"Hi, welcome to our store. How can I help you? I want to buy some flowers. Great, what kind are you looking for? Red roses, please. We have a dozen red roses for $40. Sounds good, can you deliver them today? Yes, we can deliver within 24 hours."

Example output:
[
    {"Assistant": "Hi, welcome to our store. How can I help you?"},
    {"User": "I want to buy some flowers."},
    {"Assistant": "Great, what kind are you looking for?"},
    {"User": "Red roses, please."},
    {"Assistant": "We have a dozen red roses for $40."},
    {"User": "Sounds good, can you deliver them today?"},
    {"Assistant": "Yes, we can deliver within 24 hours."}
]

Important: Return ONLY the JSON array. Any additional text, markdown, or explanations will break the system.
"""

class AudioTranscribeInput(BaseModel):
    audio_url: str
    session_id: Optional[str] = None

class TranscriptionResponse(BaseModel):
    transcription: str
    diarized_conversation: List[Dict[str, str]]
    processing_time_ms: int
    audio_duration_estimate: str
    status: str

@router.post("/transcribe", response_model=TranscriptionResponse)
async def transcribe_audio(request: Request, transcribe_input: AudioTranscribeInput):
    start_time = datetime.now()
    try:
        current_db_manager = request.app.state.db_manager

        if not transcribe_input.audio_url.strip():
            raise HTTPException(status_code=400, detail="Audio URL is required.")

        if not await whisper_service.health_check():
            raise HTTPException(status_code=503, detail="Whisper not ready.")

        transcription = await whisper_service.transcribe_from_url(transcribe_input.audio_url)
        print(f"Transcription: {transcription}")
        if not transcription.strip():
            raise HTTPException(status_code=400, detail="No speech detected.")

        prompt = f"{DIARIZATION_PROMPT}\n\nTranscription:\n{transcription}"
        relevant_context = {}

        if transcribe_input.session_id:
            session = await current_db_manager.get_session(transcribe_input.session_id)
            if session:
                relevant_context = current_db_manager.extract_relevant_context(session)

        response = await llm_service.generate_response(
            user_message=prompt,
            relevant_context=relevant_context,
            chat_history=[],
            vector_store=None,
              # Reduce verbosity
             # Enforce JSON if supported
        )
        print(f"Raw LLM response: {response}")

        try:
            reply = response["replies"][0] if response["replies"] else "[]"
            reply = reply.strip()
            print(f"Extracted reply: {reply}")

            # Extract JSON between ```json ... ``` or ``` ... ```
            json_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', reply)
            if json_match:
                reply = json_match.group(1).strip()
                print(f"JSON block extracted: {reply}")
            else:
                # Check if reply is valid JSON
                try:
                    json.loads(reply)
                    print(f"Raw reply is valid JSON: {reply}")
                except json.JSONDecodeError:
                    print(f"Raw reply is not JSON, using empty array")
                    reply = "[]"

            diarized = json.loads(reply)
            print(f"Parsed diarized JSON: {diarized}")

            if not isinstance(diarized, list):
                raise ValueError("Diarization not a list")
            for entry in diarized:
                if not isinstance(entry, dict) or len(entry) != 1 or list(entry.keys())[0] not in ["Assistant", "User"]:
                    raise ValueError("Invalid diarization entry format")

        except Exception as e:
            print(f"Diarization error: {str(e)}")
            print(f"Raw LLM response: {response}")
            # Fallback: return raw transcription as a single User entry
            diarized = [{"User": transcription}]
            duration_ms = (datetime.now() - start_time).total_seconds() * 1000
            word_count = len(transcription.split())
            duration_estimate = f"~{max(1, word_count / 150):.1f} minutes"
            return TranscriptionResponse(
                transcription=transcription,
                diarized_conversation=diarized,
                processing_time_ms=int(duration_ms),
                audio_duration_estimate=duration_estimate,
                status="partial_success"
            )

        duration_ms = (datetime.now() - start_time).total_seconds() * 1000
        word_count = len(transcription.split())
        duration_estimate = f"~{max(1, word_count / 150):.1f} minutes"

        return TranscriptionResponse(
            transcription=transcription,
            diarized_conversation=diarized,
            processing_time_ms=int(duration_ms),
            audio_duration_estimate=duration_estimate,
            status="success"
        )

    except Exception as e:
        print(f"Transcription error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")