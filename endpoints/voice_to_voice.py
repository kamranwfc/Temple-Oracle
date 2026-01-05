from fastapi import APIRouter, UploadFile, File, Request, HTTPException
from fastapi.responses import StreamingResponse
import os
import io
from datetime import datetime
from utils.audio_utils import validate_audio_file, convert_to_wav, clean_text_for_header
from services.voice_processor import VoiceProcessor
from ollama_service import llm_service
from database import db_manager
import tempfile

from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
voice_processor = VoiceProcessor()
router = APIRouter()

session_vector_stores = {}

async def retrieve_chunks_from_all_faiss(query: str, top_k_per_index: int = 3) -> list[str]:
    """Retrieve relevant chunks from all FAISS vector stores"""
    vectorstore_path = "vector_store"
    os.makedirs(vectorstore_path, exist_ok=True)

    # Download missing vector stores from MongoDB
    await db_manager.download_all_vectorstores(local_folder=vectorstore_path)

    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    all_chunks = []

    # Debugging: List all files in vector_store
    print(f" Files in vector_store: {os.listdir(vectorstore_path)}")

    for file in os.listdir(vectorstore_path):
        if file.endswith(".faiss"):
            base_name = file.replace(".faiss", "")
            faiss_file_path = os.path.join(vectorstore_path, file)
            pkl_file_path = os.path.join(vectorstore_path, f"{base_name}.pkl")

            # Check if both .faiss and .pkl files exist
            if os.path.exists(faiss_file_path) and os.path.exists(pkl_file_path):
                try:
                    # Create a temporary directory to copy FAISS files
                    with tempfile.TemporaryDirectory() as tmpdir:
                        tmp_faiss_path = os.path.join(tmpdir, "index.faiss")
                        tmp_pkl_path = os.path.join(tmpdir, "index.pkl")
                        
                        # Copy files to temporary directory
                        with open(faiss_file_path, "rb") as f:
                            faiss_bytes = f.read()
                        with open(pkl_file_path, "rb") as f:
                            pkl_bytes = f.read()
                        
                        with open(tmp_faiss_path, "wb") as f:
                            f.write(faiss_bytes)
                        with open(tmp_pkl_path, "wb") as f:
                            f.write(pkl_bytes)

                        # Load FAISS index from temporary directory
                        vs = FAISS.load_local(tmpdir, embeddings)
                        # Perform similarity search
                        results = vs.similarity_search_with_score(query, k=top_k_per_index)
                        
                        # Add source information to results
                        for doc, score in results:
                            doc.metadata['source'] = base_name
                            doc.metadata['score'] = score
                            all_chunks.append(doc)
                        
                        print(f" Loaded and searched {base_name}: Found {len(results)} chunks")
                except Exception as e:
                    print(f" Failed to load {base_name}: {e}")
            else:
                print(f" Missing files for {base_name}: .faiss or .pkl not found")

    # Prioritize chunks dynamically based on name matches in the query
    prioritized_chunks = []
    other_chunks = []
    query_lower = query.lower()
    
    for chunk in all_chunks:
        source = chunk.metadata.get('source', '').lower()
        # Check if any word in the query matches the source name
        query_words = query_lower.split()
        name_match = any(word in source for word in query_words if len(word) > 3)  # Avoid short words
        if name_match:
            prioritized_chunks.append(chunk)
        else:
            other_chunks.append(chunk)

    # Combine prioritized and other chunks, ensuring top_k_per_index results
    all_chunks = prioritized_chunks + other_chunks
    # Sort by score in descending order
    all_chunks = sorted(all_chunks, key=lambda x: x.metadata.get('score', 0), reverse=True)

    # Debugging: Print top chunks with source and score
    print(f" Top {top_k_per_index} chunks:")
    for i, chunk in enumerate(all_chunks[:top_k_per_index], 1):
        print(f"  {i}. Source: {chunk.metadata.get('source', 'unknown')}, Score: {chunk.metadata.get('score', 'N/A')}, Content: {chunk.page_content[:100]}...")

    return [doc.page_content for doc in all_chunks[:top_k_per_index]]

@router.post("/voice-to-voice")
async def voice_to_voice(
    request: Request,
    audio: UploadFile = File(...),
    session_id: str = "default_session",
):
    start_time = datetime.now()
    try:
        current_db_manager = request.app.state.db_manager

        audio_data = await validate_audio_file(audio)
        file_ext = os.path.splitext(audio.filename)[1].lower().replace('.', '')
        if file_ext != "wav":
            audio_data = await convert_to_wav(audio_data, file_ext)

        transcribed_text = await voice_processor.transcribe_audio(audio_data)
        if not transcribed_text:
            raise HTTPException(status_code=400, detail="Could not transcribe audio.")

        session = await current_db_manager.get_session(session_id)
        if not session:
            default_sys_instruction = {
                "instructions": "You are Asim, a human customer support member for Workforce..."
            }
            default_session = {
                "_id": session_id,
                "sys_instruction": default_sys_instruction,
                "profile_info": {},
                "customer_info": {"customer_name": "Voice User"},
                "chat_history": [],
                "created_at": datetime.now()
            }
            await current_db_manager.create_session(default_session)
            session = await current_db_manager.get_session(session_id)

        context = current_db_manager.extract_relevant_context(session)
        history = current_db_manager.get_recent_chat_history(session, limit=6)
        vector_store = session_vector_stores.get(session_id)

        # Retrieve relevant chunks from all FAISS vector stores
        try:
            retrieved_chunks = await retrieve_chunks_from_all_faiss(
                query=transcribed_text,
                top_k_per_index=3
            )
            print(f" Retrieved {len(retrieved_chunks)} chunks from vector stores")
        except Exception as e:
            print(f" Error retrieving chunks: {e}")
            retrieved_chunks = []

        if isinstance(context, str):
            # If context is a string, create a basic dictionary structure
            session_context = {
                "agent_name": session.get("agent_info", {}).get("name", "Agent"),
                "agent_role": session.get("agent_info", {}).get("role", "Customer Service Rep"),
                "email": session.get("agent_info", {}).get("email", ""),
                "age": session.get("agent_info", {}).get("age", ""),
                "phone": session.get("agent_info", {}).get("phone", ""),
                "biography": session.get("agent_info", {}).get("biography", ""),
                "speciality": session.get("agent_info", {}).get("speciality", ""),
                "region": session.get("agent_info", {}).get("region", ""),
                "customer_name": session.get("customer_info", {}).get("customer_name", "Customer"),
                "customer_email": session.get("customer_info", {}).get("customer_email", ""),
                "recent_activity": session.get("recent_activity", []),
                "recent_calls": session.get("recent_calls", []),
                "instructions": "Provide helpful customer service"
            }
            # Add the retrieved chunks as additional context
            if retrieved_chunks:
                chunk_context = "\n\n=== This is a Extra Document answer the question if someone ask form there ===\n"
                for i, chunk in enumerate(retrieved_chunks, 1):
                    chunk_context += f"\n[Document {i}]:\n{chunk}\n"
                chunk_context += "\n=== END DOCUMENT EXCERPTS ===\n"
                session_context["additional_context"] = chunk_context
        else:
            # Context is already a dictionary, add retrieved chunks to it
            session_context = context.copy()
            if retrieved_chunks:
                chunk_context = "\n\n=== This is a Extra Document answer the question if someone ask form there ===\n"
                for i, chunk in enumerate(retrieved_chunks, 1):
                    chunk_context += f"\n[Document {i}]:\n{chunk}\n"
                chunk_context += "\n=== END DOCUMENT EXCERPTS ===\n"
                session_context["additional_context"] = chunk_context

        print(session_context)

        response = await llm_service.generate_response(
            user_message=transcribed_text,
            relevant_context=session_context,
            chat_history=history,
            vector_store=vector_store
        )
        response_text = response["replies"][0] if response["replies"] else "Sorry, I couldn't generate a response."

        await current_db_manager.update_chat_history(
            session_id,
            {"message": transcribed_text, "timestamp": datetime.now()},
            response_text
        )

        audio_response = await voice_processor.text_to_speech(response_text)
        if not audio_response:
            raise HTTPException(status_code=500, detail="TTS failed.")

        duration = (datetime.now() - start_time).total_seconds() * 1000
        return StreamingResponse(
            io.BytesIO(audio_response),
            media_type="audio/wav",
            headers={
                "X-Session-ID": session_id,
                "X-Transcribed-Text": clean_text_for_header(transcribed_text),
                "X-Response-Text": clean_text_for_header(response_text),
                "X-Processing-Time-Ms": str(int(duration))
            }
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Voice-to-voice failed: {str(e)}")
