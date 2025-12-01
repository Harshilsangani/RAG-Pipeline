"""
Document chunker module for splitting documents into manageable pieces.
Implements configurable chunk size and overlap.
"""

from dataclasses import dataclass
from typing import Optional

from config.settings import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class Chunk:
    """
    Represents a document chunk.
    
    Attributes:
        content: The text content of the chunk
        metadata: Dictionary containing metadata (document_id, page_num, etc.)
    """
    content: str
    metadata: dict


class DocumentChunker:
    """
    Chunks documents into overlapping segments.
    Supports configurable chunk size and overlap.
    """
    
    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> None:
        """
        Initialize the document chunker.
        
        Args:
            chunk_size: Size of each chunk in characters (uses settings if None)
            chunk_overlap: Number of overlapping characters (uses settings if None)
        """
        settings = get_settings()
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")
        
        logger.info(f"Initialized chunker with size={self.chunk_size}, overlap={self.chunk_overlap}")
    
    def chunk(self, document: str, document_id: str = "unknown") -> list[Chunk]:
        """
        Split a document into overlapping chunks.
        
        Args:
            document: Text to chunk
            document_id: Identifier for the document (for metadata)
            
        Returns:
            list[Chunk]: List of chunks with metadata
        """
        if not document or not document.strip():
            logger.warning(f"Empty document provided: {document_id}")
            return []
        
        chunks = []
        stride = self.chunk_size - self.chunk_overlap
        
        # Generate chunks
        for i in range(0, len(document), stride):
            chunk_text = document[i : i + self.chunk_size]
            
            if chunk_text.strip():  # Only create chunks with non-empty content
                chunk = Chunk(
                    content=chunk_text,
                    metadata={
                        "document_id": document_id,
                        "start_char": i,
                        "end_char": min(i + self.chunk_size, len(document)),
                        "chunk_index": len(chunks),
                    }
                )
                chunks.append(chunk)
            
            # Break if we've reached the end
            if i + self.chunk_size >= len(document):
                break
        
        logger.info(f"Created {len(chunks)} chunks for document: {document_id}")
        return chunks
    
    def chunk_multiple(
        self,
        documents: dict[str, str],
    ) -> list[Chunk]:
        """
        Chunk multiple documents.
        
        Args:
            documents: Dictionary mapping document IDs to content
            
        Returns:
            list[Chunk]: Combined list of all chunks
        """
        all_chunks = []
        
        for doc_id, content in documents.items():
            chunks = self.chunk(content, document_id=doc_id)
            all_chunks.extend(chunks)
        
        logger.info(f"Created {len(all_chunks)} total chunks from {len(documents)} documents")
        return all_chunks
    
    def update_config(self, chunk_size: int, chunk_overlap: int) -> None:
        """
        Update chunking configuration.
        
        Args:
            chunk_size: New chunk size
            chunk_overlap: New chunk overlap
            
        Raises:
            ValueError: If parameters are invalid
        """
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")
        
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        logger.info(f"Updated chunker config: size={chunk_size}, overlap={chunk_overlap}")


class SentenceChunker(DocumentChunker):
    """
    Advanced chunker that attempts to chunk at sentence boundaries.
    Produces cleaner chunks than character-based chunking.
    """
    
    def chunk(self, document: str, document_id: str = "unknown") -> list[Chunk]:
        """
        Chunk document at sentence boundaries.
        
        Args:
            document: Text to chunk
            document_id: Identifier for the document
            
        Returns:
            list[Chunk]: List of chunks
        """
        if not document or not document.strip():
            logger.warning(f"Empty document provided: {document_id}")
            return []
        
        # Split into sentences (simple heuristic)
        sentences = document.replace('\n', ' ').split('. ')
        sentences = [s.strip() + '.' if s.strip() else s for s in sentences]
        
        chunks = []
        current_chunk = ""
        chunk_start_idx = 0
        
        for sent_idx, sentence in enumerate(sentences):
            test_chunk = current_chunk + sentence + " "
            
            if len(test_chunk) > self.chunk_size and current_chunk:
                # Save current chunk
                chunk = Chunk(
                    content=current_chunk.strip(),
                    metadata={
                        "document_id": document_id,
                        "start_char": chunk_start_idx,
                        "end_char": chunk_start_idx + len(current_chunk),
                        "chunk_index": len(chunks),
                    }
                )
                chunks.append(chunk)
                
                # Start new chunk with overlap
                overlap_sentences = sentences[max(0, sent_idx - 2):sent_idx]
                current_chunk = " ".join(overlap_sentences) + " " + sentence + " "
                chunk_start_idx = chunk_start_idx + len(current_chunk) - self.chunk_overlap
            else:
                current_chunk = test_chunk
        
        # Add remaining chunk
        if current_chunk.strip():
            chunk = Chunk(
                content=current_chunk.strip(),
                metadata={
                    "document_id": document_id,
                    "start_char": chunk_start_idx,
                    "end_char": chunk_start_idx + len(current_chunk),
                    "chunk_index": len(chunks),
                }
            )
            chunks.append(chunk)
        
        logger.info(f"Created {len(chunks)} sentence-based chunks for document: {document_id}")
        return chunks
