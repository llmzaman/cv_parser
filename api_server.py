"""
FastAPI server for CV Parser
Run with: uvicorn api_server:app --reload --port 8000
"""

import os
import io
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from cv_parser import parse_cv_from_bytes
from dotenv import load_dotenv; load_dotenv()

app = FastAPI(
    title="CV Parser API",
    description="Parse CV/Resume images into structured JSON using Groq Vision + LangGraph",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {"message": "CV Parser API", "docs": "/docs", "endpoint": "POST /parse"}


@app.post("/parse")
async def parse_resume(
    file: UploadFile = File(...),
    api_key: str = Form(...)
):
    """Parse a CV/Resume image and return structured JSON."""
    
    # Validate file type
    allowed_types = [
        "image/jpeg", "image/jpg", "image/png", "image/webp", "image/gif",
        "application/pdf",
    ]
    content_type = file.content_type
    # Some browsers send 'application/octet-stream' for PDFs — also accept by extension
    filename = file.filename or ""
    if content_type not in allowed_types:
        if filename.lower().endswith(".pdf"):
            content_type = "application/pdf"
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type: {content_type}. Supported: PDF, JPG, PNG, WEBP"
            )

    # Read file
    image_bytes = await file.read()
    if len(image_bytes) > 10 * 1024 * 1024:  # 10MB limit
        raise HTTPException(status_code=400, detail="File too large. Max 10MB.")

    # Parse
    result = parse_cv_from_bytes(image_bytes, content_type, api_key)
    
    if not result.get("success"):
        raise HTTPException(status_code=500, detail=result.get("error", "Parsing failed"))

    return JSONResponse(content=result)


@app.get("/health")
async def health():
    return {"status": "ok"}
