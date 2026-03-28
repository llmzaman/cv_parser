"""
CV Parser using Groq Vision API + LangChain + LangGraph
Supports: JPG, PNG, WEBP, GIF, PDF (single or multi-page)
"""

import base64
import json
import os
import io
from typing import TypedDict, Optional, List
from pathlib import Path
import datetime

import fitz  # PyMuPDF

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv
load_dotenv()


# ─── PDF → Images ─────────────────────────────────────────────────────────────

def pdf_to_images(pdf_bytes: bytes, dpi: int = 150) -> List[bytes]:
    """
    Convert each page of a PDF to a PNG image (bytes).
    DPI 150 is a good balance between quality and token usage.
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    images = []
    matrix = fitz.Matrix(dpi / 72, dpi / 72)  # scale factor from 72dpi baseline
    for page in doc:
        pix = page.get_pixmap(matrix=matrix, colorspace=fitz.csRGB)
        images.append(pix.tobytes("png"))
    doc.close()
    return images


def pdf_bytes_to_base64_pages(pdf_bytes: bytes, dpi: int = 150) -> List[str]:
    """Return list of base64-encoded PNG strings, one per PDF page."""
    return [base64.b64encode(img).decode("utf-8") for img in pdf_to_images(pdf_bytes, dpi)]


# ─── State Definition ────────────────────────────────────────────────────────

class CVParserState(TypedDict):
    # Support multiple pages (PDFs); single image = list of 1
    pages_base64: List[str]          # list of base64 PNG strings
    image_media_type: str            # always image/png after conversion
    total_pages: int
    raw_extraction: Optional[str]
    structured_json: Optional[dict]
    validation_errors: Optional[list]
    final_output: Optional[dict]
    error: Optional[str]


# ─── LangGraph Nodes ──────────────────────────────────────────────────────────

def extract_text_from_cv(state: CVParserState) -> CVParserState:
    """Node 1: Use Groq vision model to extract raw text/data from CV page(s).
    Handles single images and multi-page PDFs by processing each page and merging.
    """
    try:
        llm = ChatGroq(
            model="meta-llama/llama-4-scout-17b-16e-instruct",
            api_key=os.environ.get("GROQ_API_KEY"),
            temperature=0.0,
        )

        system_prompt = SystemMessage(content="""You are an expert CV/Resume parser. 
Your task is to extract ALL information from the provided CV/Resume image with 100% accuracy.
Extract every piece of information visible, including text that may be small or in sidebars.
Be thorough and comprehensive.""")

        pages = state["pages_base64"]
        total = state["total_pages"]
        all_extractions = []

        for i, page_b64 in enumerate(pages):
            page_label = f"page {i+1}/{total}" if total > 1 else "the CV"
            human_message = HumanMessage(content=[
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{page_b64}"}
                },
                {
                    "type": "text",
                    "text": f"""Extract ALL the information from {page_label} of this CV/Resume.
List everything: personal info, contact details, work experience, education,
skills, certifications, languages, projects, publications, references, and any other sections.
Be exhaustive and precise."""
                }
            ])
            response = llm.invoke([system_prompt, human_message])
            prefix = f"=== PAGE {i+1} ===\n" if total > 1 else ""
            all_extractions.append(prefix + response.content)

        return {**state, "raw_extraction": "\n\n".join(all_extractions)}

    except Exception as e:
        return {**state, "error": f"Extraction failed: {str(e)}"}


def structure_into_json(state: CVParserState) -> CVParserState:
    """Node 2: Convert raw extraction into structured JSON."""
    if state.get("error"):
        return state

    try:
        llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            api_key=os.environ.get("GROQ_API_KEY"),
            temperature=0.0,
        )

        system_prompt = SystemMessage(content="""You are a data structuring expert. 
Convert raw CV/Resume text into a clean, structured JSON object.
Return ONLY valid JSON, no markdown, no explanation, no code blocks.
Use null for missing fields, empty arrays [] for missing lists.""")

        json_schema = """{
  "personal_info": {
    "full_name": "string",
    "title": "string | null",
    "email": "string | null",
    "phone": "string | null",
    "location": "string | null",
    "linkedin": "string | null",
    "github": "string | null",
    "website": "string | null",
    "other_links": ["string"]
  },
  "summary": "string | null",
  "work_experience": [
    {
      "company": "string",
      "position": "string",
      "start_date": "string | null",
      "end_date": "string | null",
      "location": "string | null",
      "description": "string | null",
      "achievements": ["string"]
    }
  ],
  "education": [
    {
      "institution": "string",
      "degree": "string | null",
      "field_of_study": "string | null",
      "start_date": "string | null",
      "end_date": "string | null",
      "gpa": "string | null",
      "honors": "string | null"
    }
  ],
  "skills": {
    "technical": ["string"],
    "soft": ["string"],
    "languages": [{"language": "string", "proficiency": "string | null"}],
    "tools": ["string"],
    "other": ["string"]
  },
  "certifications": [
    {
      "name": "string",
      "issuer": "string | null",
      "date": "string | null",
      "credential_id": "string | null"
    }
  ],
  "projects": [
    {
      "name": "string",
      "description": "string | null",
      "technologies": ["string"],
      "url": "string | null",
      "date": "string | null"
    }
  ],
  "publications": [
    {
      "title": "string",
      "publisher": "string | null",
      "date": "string | null",
      "url": "string | null"
    }
  ],
  "awards": [
    {
      "title": "string",
      "issuer": "string | null",
      "date": "string | null",
      "description": "string | null"
    }
  ],
  "volunteer": [
    {
      "organization": "string",
      "role": "string | null",
      "start_date": "string | null",
      "end_date": "string | null",
      "description": "string | null"
    }
  ],
  "references": "string | null",
  "additional_info": "string | null"
}"""

        human_message = HumanMessage(content=f"""Convert this CV/Resume data into the exact JSON schema below.
Return ONLY the JSON object, nothing else.

SCHEMA:
{json_schema}

RAW CV DATA:
{state['raw_extraction']}""")

        response = llm.invoke([system_prompt, human_message])
        
        # Parse JSON response
        raw_json = response.content.strip()
        # Remove potential markdown code blocks if present
        if raw_json.startswith("```"):
            raw_json = raw_json.split("```")[1]
            if raw_json.startswith("json"):
                raw_json = raw_json[4:]
        raw_json = raw_json.strip()
        
        structured = json.loads(raw_json)
        return {**state, "structured_json": structured}

    except json.JSONDecodeError as e:
        return {**state, "error": f"JSON parsing failed: {str(e)}", "structured_json": None}
    except Exception as e:
        return {**state, "error": f"Structuring failed: {str(e)}"}


def validate_and_enrich(state: CVParserState) -> CVParserState:
    """Node 3: Validate the JSON and add metadata."""
    if state.get("error") or not state.get("structured_json"):
        return state

    errors = []
    data = state["structured_json"]

    # Validation checks
    personal = data.get("personal_info", {})
    if not personal.get("full_name"):
        errors.append("Missing: full_name in personal_info")
    if not personal.get("email") and not personal.get("phone"):
        errors.append("Warning: No contact information found (email or phone)")

    work_exp = data.get("work_experience", [])
    for i, job in enumerate(work_exp):
        if not job.get("company"):
            errors.append(f"Warning: work_experience[{i}] missing company name")

    # Build final output with metadata
    final_output = {
        "metadata": {
            "parser_version": "1.1.0",
            "models_used": {
                "vision_extraction": "meta-llama/llama-4-scout-17b-16e-instruct",
                "structuring": "llama-3.3-70b-versatile"
            },
            "total_pages_processed": state.get("total_pages", 1),
            "validation_warnings": errors,
            "sections_found": [
                section for section in [
                    "personal_info", "summary", "work_experience", "education",
                    "skills", "certifications", "projects", "publications",
                    "awards", "volunteer"
                ]
                if data.get(section) and data[section] not in [None, [], {}]
            ],
            "total_experience_entries": len(work_exp),
            "total_education_entries": len(data.get("education", [])),
            "total_skills": (
                len(data.get("skills", {}).get("technical", [])) +
                len(data.get("skills", {}).get("soft", [])) +
                len(data.get("skills", {}).get("tools", []))
            )
        },
        "data": data
    }

    return {**state, "validation_errors": errors, "final_output": final_output}


def should_continue(state: CVParserState) -> str:
    """Conditional edge: check for errors."""
    if state.get("error"):
        return "error"
    return "continue"


# ─── Build LangGraph ──────────────────────────────────────────────────────────

def build_cv_parser_graph():
    """Build and compile the LangGraph pipeline."""
    workflow = StateGraph(CVParserState)

    # Add nodes
    workflow.add_node("extract", extract_text_from_cv)
    workflow.add_node("structure", structure_into_json)
    workflow.add_node("validate", validate_and_enrich)

    # Set entry point
    workflow.set_entry_point("extract")

    # Add edges with conditional routing
    workflow.add_conditional_edges(
        "extract",
        should_continue,
        {"continue": "structure", "error": END}
    )
    workflow.add_conditional_edges(
        "structure",
        should_continue,
        {"continue": "validate", "error": END}
    )
    workflow.add_edge("validate", END)

    return workflow.compile()


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _build_state(pages_b64: List[str]) -> CVParserState:
    return {
        "pages_base64": pages_b64,
        "image_media_type": "image/png",
        "total_pages": len(pages_b64),
        "raw_extraction": None,
        "structured_json": None,
        "validation_errors": None,
        "final_output": None,
        "error": None,
    }

def _run(state: CVParserState) -> dict:
    graph = build_cv_parser_graph()
    result = graph.invoke(state)
    if result.get("error"):
        return {"success": False, "error": result["error"]}
    return {"success": True, **result["final_output"]}


# ─── Main Parser Functions ────────────────────────────────────────────────────

def parse_cv(file_path: str, api_key: str) -> dict:
    """
    Parse a CV/Resume from a file path.
    Supports: PDF, JPG, JPEG, PNG, WEBP, GIF

    Args:
        file_path: Path to the CV file
        api_key:   Groq API key

    Returns:
        Structured JSON output dict
    """
    os.environ["GROQ_API_KEY"] = api_key

    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    raw = path.read_bytes()
    return parse_cv_from_bytes(raw, path.suffix.lower(), api_key)


def parse_cv_from_bytes(file_bytes: bytes, ext_or_mime: str, api_key: str) -> dict:
    """
    Parse CV from raw bytes.  Accepts file extension ('.pdf', '.jpg', …)
    or MIME type ('application/pdf', 'image/jpeg', …).

    Args:
        file_bytes:    Raw file bytes
        ext_or_mime:   File extension or MIME type string
        api_key:       Groq API key
    """
    os.environ["GROQ_API_KEY"] = api_key

    is_pdf = "pdf" in ext_or_mime.lower()

    if is_pdf:
        pages_b64 = pdf_bytes_to_base64_pages(file_bytes)
        if not pages_b64:
            return {"success": False, "error": "PDF appears to be empty (0 pages)."}
    else:
        # Single image — wrap in a list
        pages_b64 = [base64.b64encode(file_bytes).decode("utf-8")]

    return _run(_build_state(pages_b64))


# ─── CLI Usage ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    import argparse

    parser = argparse.ArgumentParser(description="CV/Resume Parser using Groq Vision (supports PDF + images)")
    parser.add_argument("file", help="Path to CV file (PDF, JPG, PNG, WEBP)")
    parser.add_argument("--api-key", help="Groq API key (or set GROQ_API_KEY env var)")
    parser.add_argument("--output", help="Output JSON file path (optional)")
    args = parser.parse_args()

    api_key = args.api_key or os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("Error: Groq API key required. Use --api-key or set GROQ_API_KEY env var.")
        sys.exit(1)

    print(f"Parsing CV: {args.file}")
    print("Running LangGraph pipeline...")

    result = parse_cv(args.file, api_key)

    if not result.get("success"):
        print(f"Error: {result.get('error')}")
        sys.exit(1)

    pages = result.get("metadata", {}).get("total_pages_processed", 1)
    print(f"  ✓ Processed {pages} page(s)")

   

    output_dir = Path(args.output).parent if args.output else Path.cwd() / "output"
    output_dir.mkdir(exist_ok=True)

    filename = args.output if args.output else output_dir / f"cv_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

    with open(filename, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"✓ Output saved to: {filename}")
    print(filename)

  
