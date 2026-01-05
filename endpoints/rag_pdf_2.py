from fastapi import APIRouter, File, UploadFile, HTTPException
from utils.pdf_utils import extract_text_from_pdf
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from database_2 import db_manager_2  # MongoDB GridFS wrapper
import os
import io
import tempfile
import shutil

router = APIRouter()

@router.post("/v2/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed.")

    contents = await file.read()
    text = extract_text_from_pdf(contents)

    if not text:
        raise HTTPException(status_code=400, detail="Failed to extract text from PDF.")

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    docs = splitter.create_documents([text])

    # Embedding model
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")

    # Create FAISS vector store
    vectorstore_2 = FAISS.from_documents(docs, embeddings)

    # Save to temporary directory
    with tempfile.TemporaryDirectory() as tmpdir:
        vectorstore_2.save_local(tmpdir)

        # Read both index.faiss and index.pkl files
        with open(os.path.join(tmpdir, "index.faiss"), "rb") as f:
            faiss_data = f.read()
        with open(os.path.join(tmpdir, "index.pkl"), "rb") as f:
            pkl_data = f.read()

    # Store into GridFS
    await db_manager_2.save_vectorstore_to_gridfs(
        faiss_bytes=faiss_data,
        pkl_bytes=pkl_data,
        filename=file.filename,
    )


    return {"message": f"Successfully uploaded and stored vector store for {file.filename}"}

@router.delete("/v2/clear-uploads", response_model=dict)
async def clear_all_uploaded_files():
    try:
        # 1. Clear knowledge_base collection entries
        deleted = await db_manager_2.knowledge_base.delete_many({})

        # 2. Remove all GridFS files (fs.files + fs.chunks)
        async for file in db_manager_2.fs_bucket.find():
            await db_manager_2.fs_bucket.delete(file._id)  # Fixed here

        # 3. Clear FAISS vector store folder if present
        vector_store_path = "vector_store_2"
        if os.path.exists(vector_store_path):
            shutil.rmtree(vector_store_path)
            os.makedirs(vector_store_path, exist_ok=True)

        return {
            "message": "✅ All uploaded files cleared from DB and disk.",
            "files_deleted": deleted.deleted_count
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error clearing uploads: {str(e)}")