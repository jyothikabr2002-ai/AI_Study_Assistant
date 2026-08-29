"""
PDF Processor Module
Handles PDF text extraction while preserving page numbers, and splits content into semantically rich chunks for vector embeddings.
"""

import os
import re
from typing import List, Dict, Any, Tuple
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter


class PDFProcessingError(Exception):
    """Custom exception raised when PDF processing fails."""
    pass


class PDFProcessor:
    """Processes PDF documents, extracting page-indexed text and splitting into chunks."""

    def __init__(self, chunk_size: int = 700, chunk_overlap: int = 120):
        """
        Initialize the PDF processor.

        Args:
            chunk_size: Maximum character length per text chunk.
            chunk_overlap: Overlap between consecutive chunks to maintain context continuity.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", "? ", "! ", " ", ""],
            length_function=len,
        )

    def extract_text_by_pages(self, file_path: str) -> List[Dict[str, Any]]:
        """
        Extracts text from each page of a PDF document.

        Args:
            file_path: Absolute or relative path to the PDF file.

        Returns:
            List of dictionaries containing page number (1-indexed) and extracted text.

        Raises:
            PDFProcessingError: If the file cannot be read, is corrupted, or has no text.
        """
        if not os.path.exists(file_path):
            raise PDFProcessingError(f"File not found: {file_path}")

        try:
            reader = PdfReader(file_path)
        except Exception as e:
            raise PDFProcessingError(f"Failed to read PDF file '{os.path.basename(file_path)}': {str(e)}")

        if reader.is_encrypted:
            try:
                # Try decrypting with blank password
                reader.decrypt("")
            except Exception:
                raise PDFProcessingError(f"The PDF '{os.path.basename(file_path)}' is password protected.")

        total_pages = len(reader.pages)
        if total_pages == 0:
            raise PDFProcessingError(f"The PDF '{os.path.basename(file_path)}' contains 0 pages.")

        pages_data = []
        total_extracted_length = 0

        for page_idx, page in enumerate(reader.pages):
            page_num = page_idx + 1
            try:
                page_text = page.extract_text() or ""
            except Exception as e:
                page_text = ""

            # Normalize whitespace while preserving line breaks
            cleaned_text = self._clean_text(page_text)
            total_extracted_length += len(cleaned_text)

            pages_data.append({
                "page_number": page_num,
                "text": cleaned_text,
                "raw_char_count": len(page_text)
            })

        if total_extracted_length == 0:
            raise PDFProcessingError(
                f"No extractable text found in '{os.path.basename(file_path)}'. "
                "The PDF might contain scanned images without OCR."
            )

        return pages_data

    def process_and_chunk_pdf(self, file_path: str, document_name: str = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Extracts text page-by-page and splits it into chunks with rich metadata.

        Args:
            file_path: Path to the PDF file.
            document_name: Optional override for document display name.

        Returns:
            Tuple of (list of chunk objects, summary statistics dict)
        """
        if not document_name:
            document_name = os.path.basename(file_path)

        # Sanitize document id component for vector ID naming
        safe_doc_id = re.sub(r'[^a-zA-Z0-9_-]', '_', document_name.lower())

        pages_data = self.extract_text_by_pages(file_path)
        total_pages = len(pages_data)

        chunks_data: List[Dict[str, Any]] = []
        chunk_counter = 0

        for page_info in pages_data:
            page_num = page_info["page_number"]
            page_text = page_info["text"]

            if not page_text.strip():
                continue

            # Split page text into chunks
            splits = self.text_splitter.split_text(page_text)

            for split_idx, split_text in enumerate(splits):
                cleaned_chunk = split_text.strip()
                if not cleaned_chunk:
                    continue

                chunk_counter += 1
                chunk_id = f"{safe_doc_id}_p{page_num}_c{split_idx + 1}"

                chunk_obj = {
                    "id": chunk_id,
                    "text": cleaned_chunk,
                    "metadata": {
                        "document_name": document_name,
                        "page_number": int(page_num),
                        "chunk_index": int(split_idx + 1),
                        "total_pages": int(total_pages),
                        "text": cleaned_chunk,
                    }
                }
                chunks_data.append(chunk_obj)

        if not chunks_data:
            raise PDFProcessingError(
                f"Could not generate meaningful chunks from '{document_name}'. "
                "The text might be too short or whitespace-only."
            )

        stats = {
            "document_name": document_name,
            "total_pages": total_pages,
            "total_chunks": len(chunks_data),
            "file_size_bytes": os.path.getsize(file_path)
        }

        return chunks_data, stats

    def _clean_text(self, text: str) -> str:
        """Cleans and normalizes extracted text."""
        if not text:
            return ""
        # Replace non-breaking spaces and irregular unicode whitespaces
        text = text.replace('\u00a0', ' ').replace('\r\n', '\n').replace('\r', '\n')
        # Replace multiple spaces with single space
        text = re.sub(r'[ \t]+', ' ', text)
        # Replace 3 or more consecutive newlines with 2 newlines
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text.strip()
