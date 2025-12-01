"""
Unit tests for retriever.
"""

import unittest
import numpy as np
from unittest.mock import Mock, MagicMock

from src.retriever.retriever import Retriever, SearchResult
from src.ingestion.embedder import MockEmbeddingProvider, DocumentEmbedder


class TestSearchResult(unittest.TestCase):
    """Test SearchResult."""
    
    def test_search_result_creation(self) -> None:
        """Test creating a search result."""
        result = SearchResult(
            document="Test document",
            similarity_score=0.85,
            metadata={"id": "doc1"}
        )
        
        self.assertEqual(result.document, "Test document")
        self.assertEqual(result.similarity_score, 0.85)
        self.assertEqual(result.metadata["id"], "doc1")


class TestRetriever(unittest.TestCase):
    """Test Retriever."""
    
    def setUp(self) -> None:
        """Set up test fixtures."""
        # Create mock vector store
        self.mock_store = Mock()
        
        # Create embedder
        self.embedder = DocumentEmbedder(
            provider=MockEmbeddingProvider(),
            batch_size=32
        )
        
        # Create retriever
        self.retriever = Retriever(
            vector_store=self.mock_store,
            embedder=self.embedder,
            top_k=5,
            similarity_threshold=0.5
        )
    
    def test_set_top_k(self) -> None:
        """Test setting top_k."""
        self.retriever.set_top_k(10)
        self.assertEqual(self.retriever.top_k, 10)
    
    def test_set_similarity_threshold(self) -> None:
        """Test setting similarity threshold."""
        self.retriever.set_similarity_threshold(0.7)
        self.assertEqual(self.retriever.similarity_threshold, 0.7)
    
    def test_invalid_similarity_threshold(self) -> None:
        """Test that invalid threshold raises error."""
        with self.assertRaises(ValueError):
            self.retriever.set_similarity_threshold(1.5)
        
        with self.assertRaises(ValueError):
            self.retriever.set_similarity_threshold(-0.1)
    
    def test_retrieve_with_results(self) -> None:
        """Test retrieving with results."""
        # Mock store response
        self.mock_store.search.return_value = {
            'ids': [['id1', 'id2']],
            'documents': [['Document 1', 'Document 2']],
            'distances': [[0.1, 0.2]],
            'metadatas': [[{'doc_id': 'doc1'}, {'doc_id': 'doc2'}]]
        }
        
        results = self.retriever.retrieve("test query")
        
        self.assertGreater(len(results), 0)
        for result in results:
            self.assertIsInstance(result, SearchResult)
    
    def test_retrieve_no_results(self) -> None:
        """Test retrieving with no results."""
        self.mock_store.search.return_value = {
            'ids': [[]],
            'documents': [[]],
            'distances': [[]],
            'metadatas': [[]]
        }
        
        results = self.retriever.retrieve("test query")
        self.assertEqual(len(results), 0)
    
    def test_retrieve_batch(self) -> None:
        """Test batch retrieval."""
        self.mock_store.search.return_value = {
            'ids': [['id1']],
            'documents': [['Document 1']],
            'distances': [[0.1]],
            'metadatas': [[{'doc_id': 'doc1'}]]
        }
        
        queries = ["Query 1", "Query 2"]
        results = self.retriever.retrieve_batch(queries)
        
        self.assertEqual(len(results), 2)


if __name__ == "__main__":
    unittest.main()
