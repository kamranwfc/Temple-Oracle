from fastapi import APIRouter, Request, HTTPException
from datetime import datetime
from pydantic import BaseModel
from typing import Optional
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
import os
import tempfile

from ollama_service import llm_service
from database_2 import db_manager_2
from constants import CONTEXT_TEMPLATE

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
    retrieved_chunks: Optional[list[str]] = None

session_vector_stores = {}

async def retrieve_chunks_from_all_faiss(query: str, top_k_per_index: int = 3) -> list[str]:
    """Retrieve relevant chunks from all FAISS vector stores"""
    vectorstore_path = "vector_store_two"
    os.makedirs(vectorstore_path, exist_ok=True)

    # Download missing vector stores from MongoDB
    await db_manager_2.download_all_vectorstores(local_folder=vectorstore_path)

    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    all_chunks = []

    # Debugging: List all files in vector_store
    print(f"📁 Files in vector_store: {os.listdir(vectorstore_path)}")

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
                        
                        print(f"✅ Loaded and searched {base_name}: Found {len(results)} chunks")
                except Exception as e:
                    print(f"⚠️ Failed to load {base_name}: {e}")
            else:
                print(f"⚠️ Missing files for {base_name}: .faiss or .pkl not found")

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
    print(f"🔍 Top {top_k_per_index} chunks:")
    for i, chunk in enumerate(all_chunks[:top_k_per_index], 1):
        print(f"  {i}. Source: {chunk.metadata.get('source', 'unknown')}, Score: {chunk.metadata.get('score', 'N/A')}, Content: {chunk.page_content[:100]}...")

    return [doc.page_content for doc in all_chunks[:top_k_per_index]]

@router.post("/v2/chat", response_model=ChatResponse)
async def chat_with_all_context(request: Request, message_input: MessageInput):
    """Chat endpoint that includes context from all vector stores"""
    start_time = datetime.now()
    

    if not message_input.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    session = await db_manager_2.get_session(message_input.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    # Get session context and chat history
    context = db_manager_2.extract_relevant_context(session)
    history = db_manager_2.get_recent_chat_history(session, limit=6)
    vector_store = session_vector_stores.get(message_input.session_id)
    

    # Retrieve relevant chunks from all FAISS vector stores
    try:
        retrieved_chunks = await retrieve_chunks_from_all_faiss(
            query=message_input.message, 
            top_k_per_index=3
        )
        print(f"🔄 Retrieved {len(retrieved_chunks)} chunks from vector stores")
        # if history:
        #     print(history)
        # else:
        #     print("Hsitory is Empty")
            
    except Exception as e:
        print(f"⚠️ Error retrieving chunks: {e}")
        retrieved_chunks = []

    # Handle context properly - ensure it's a dictionary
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
            "recent_calls":session.get("recent_calls",[]),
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
           # print(session_context)

    # Generate response with enhanced context
    response = await llm_service.generate_response(
        user_message=message_input.message,
        relevant_context=session_context,
        chat_history=history,
        vector_store=vector_store
    )

    # Update chat history
    await db_manager_2.update_chat_history(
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
            "context_size_chars": len(str(session_context)),
            "rag_enhanced": len(retrieved_chunks) > 0,
            "cached_session": True,
            "single_llm_call": True,
            "vector_chunks_retrieved": len(retrieved_chunks)
        },
        retrieved_chunks=retrieved_chunks if retrieved_chunks else None
    )