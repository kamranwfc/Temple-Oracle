from fastapi import APIRouter, File, UploadFile, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List
import PyPDF2
import io
from PyPDF2 import PdfMerger

# Create router for PDF operations
router = APIRouter(prefix="/pdf", tags=["PDF Operations"])

class TextResponse(BaseModel):
    filename: str
    total_pages: int
    text: str
    character_count: int

@router.post("/merge")
async def merge_pdfs(files: List[UploadFile] = File(...)):
    """
    Merge multiple PDF files (up to 5) into a single PDF
    
    """
    # Validate number of files
    if len(files) > 5:
        raise HTTPException(status_code=400, detail="Maximum 5 PDF files allowed")
    
    if len(files) < 2:
        raise HTTPException(status_code=400, detail="At least 2 PDF files required for merging")
    
    # Validate file types
    for file in files:
        if not file.filename.endswith('.pdf'):
            raise HTTPException(status_code=400, detail=f"File {file.filename} is not a PDF")
    
    try:
        # Create a PdfMerger object
        merger = PdfMerger()
        
        # Read and merge each PDF
        for file in files:
            content = await file.read()
            pdf_stream = io.BytesIO(content)
            merger.append(pdf_stream)
        
        # Create output stream
        output_stream = io.BytesIO()
        merger.write(output_stream)
        merger.close()
        
        # Reset stream position
        output_stream.seek(0)
        
        # Return merged PDF as streaming response
        return StreamingResponse(
            io.BytesIO(output_stream.read()),
            media_type="application/pdf",
            headers={"Content-Disposition": "attachment; filename=merged.pdf"}
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error merging PDFs: {str(e)}")

@router.post("/extract-text", response_model=TextResponse)
async def extract_text_from_pdf(file: UploadFile = File(...)):
    """
    Extract complete text from a PDF file with detailed response
    """
    # Validate file type
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="File must be a PDF")
    
    try:
        # Read PDF content
        content = await file.read()
        pdf_stream = io.BytesIO(content)
        
        # Create PDF reader object
        pdf_reader = PyPDF2.PdfReader(pdf_stream)
        
        # Extract text from all pages
        extracted_text = ""
        total_pages = len(pdf_reader.pages)
        
        for page_num in range(total_pages):
            page = pdf_reader.pages[page_num]
            page_text = page.extract_text()
            extracted_text += page_text + "\n"
        
        # Clean up the text (remove excessive whitespace)
        extracted_text = extracted_text.strip()
        
        return TextResponse(
            filename=file.filename,
            total_pages=total_pages,
            text=extracted_text,
            character_count=len(extracted_text)
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error extracting text from PDF: {str(e)}")

@router.post("/extract-text-simple")
async def extract_text_simple(file: UploadFile = File(...)):
    """
    Extract text from PDF and return as simple JSON response
    """
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="File must be a PDF")
    
    try:
        content = await file.read()
        pdf_stream = io.BytesIO(content)
        pdf_reader = PyPDF2.PdfReader(pdf_stream)
        
        extracted_text = ""
        for page in pdf_reader.pages:
            extracted_text += page.extract_text() + "\n"
        
        return {"text": extracted_text.strip()}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error extracting text: {str(e)}")
    