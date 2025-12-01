"""
Unit tests for document chunker.
"""

import unittest
from src.ingestion.chunker import DocumentChunker, Chunk


class TestDocumentChunker(unittest.TestCase):
    """Test DocumentChunker."""
    
    def setUp(self) -> None:
        """Initialize test data."""
        self.chunker = DocumentChunker(chunk_size=100, chunk_overlap=20)
        self.test_doc = "This is a test document. " * 20  # ~500 chars
    
    def test_chunk_document(self) -> None:
        """Test chunking a document."""
        chunks = self.chunker.chunk(self.test_doc, "test_doc")
        
        # Should create multiple chunks
        self.assertGreater(len(chunks), 1)
        
        # Each chunk should be a Chunk object
        for chunk in chunks:
            self.assertIsInstance(chunk, Chunk)
            self.assertGreater(len(chunk.content), 0)
    
    def test_chunk_metadata(self) -> None:
        """Test that metadata is properly set."""
        chunks = self.chunker.chunk(self.test_doc, "test_doc")
        
        for i, chunk in enumerate(chunks):
            self.assertEqual(chunk.metadata["document_id"], "test_doc")
            self.assertEqual(chunk.metadata["chunk_index"], i)
            self.assertGreaterEqual(chunk.metadata["start_char"], 0)
            self.assertLessEqual(chunk.metadata["end_char"], len(self.test_doc))
    
    def test_chunk_overlap(self) -> None:
        """Test that chunks overlap."""
        chunks = self.chunker.chunk(self.test_doc, "test_doc")
        
        # With overlap, consecutive chunks should share content
        if len(chunks) > 1:
            first_end = chunks[0].metadata["end_char"]
            second_start = chunks[1].metadata["start_char"]
            self.assertLess(second_start, first_end)
    
    def test_empty_document(self) -> None:
        """Test chunking empty document."""
        chunks = self.chunker.chunk("", "empty")
        self.assertEqual(len(chunks), 0)
    
    def test_invalid_config(self) -> None:
        """Test that invalid config raises error."""
        with self.assertRaises(ValueError):
            DocumentChunker(chunk_size=100, chunk_overlap=150)
    
    def test_chunk_multiple_documents(self) -> None:
        """Test chunking multiple documents."""
        docs = {
            "doc1": "Content 1. " * 10,
            "doc2": "Content 2. " * 10,
        }
        
        chunks = self.chunker.chunk_multiple(docs)
        self.assertGreater(len(chunks), 2)
        
        # Check metadata includes document IDs
        doc_ids = set(chunk.metadata["document_id"] for chunk in chunks)
        self.assertEqual(doc_ids, {"doc1", "doc2"})
    
    def test_update_config(self) -> None:
        """Test updating chunker configuration."""
        self.chunker.update_config(200, 50)
        self.assertEqual(self.chunker.chunk_size, 200)
        self.assertEqual(self.chunker.chunk_overlap, 50)
    
    def test_update_config_invalid(self) -> None:
        """Test that invalid config update raises error."""
        with self.assertRaises(ValueError):
            self.chunker.update_config(100, 150)


if __name__ == "__main__":
    unittest.main()
