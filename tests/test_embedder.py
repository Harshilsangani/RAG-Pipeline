"""
Unit tests for embedder.
"""

import unittest
import numpy as np

from src.ingestion.embedder import (
    DocumentEmbedder,
    MockEmbeddingProvider,
    EmbeddingCache,
)


class TestMockEmbeddingProvider(unittest.TestCase):
    """Test MockEmbeddingProvider."""
    
    def setUp(self) -> None:
        """Initialize provider."""
        self.provider = MockEmbeddingProvider(embedding_dim=384)
    
    def test_embed_texts(self) -> None:
        """Test embedding texts."""
        texts = ["Hello world", "This is a test"]
        embeddings = self.provider.embed(texts)
        
        self.assertEqual(embeddings.shape, (2, 384))
        self.assertEqual(embeddings.dtype, np.float32)
    
    def test_embedding_dimension(self) -> None:
        """Test embedding dimension."""
        dim = self.provider.get_embedding_dim()
        self.assertEqual(dim, 384)
    
    def test_empty_texts(self) -> None:
        """Test with empty text list."""
        embeddings = self.provider.embed([])
        self.assertEqual(len(embeddings), 0)


class TestDocumentEmbedder(unittest.TestCase):
    """Test DocumentEmbedder."""
    
    def setUp(self) -> None:
        """Initialize embedder."""
        self.provider = MockEmbeddingProvider()
        self.embedder = DocumentEmbedder(provider=self.provider, batch_size=2)
    
    def test_embed_texts(self) -> None:
        """Test embedding multiple texts."""
        texts = ["Text 1", "Text 2", "Text 3", "Text 4", "Text 5"]
        embeddings = self.embedder.embed_texts(texts)
        
        self.assertEqual(embeddings.shape[0], len(texts))
        self.assertEqual(embeddings.shape[1], 384)
    
    def test_embed_single(self) -> None:
        """Test embedding single text."""
        text = "Single text"
        embedding = self.embedder.embed_single(text)
        
        self.assertEqual(embedding.shape, (384,))
    
    def test_batching(self) -> None:
        """Test that texts are processed in batches."""
        texts = ["Text 1", "Text 2", "Text 3", "Text 4"]
        embeddings = self.embedder.embed_texts(texts)
        
        # With batch_size=2, should have 2 batches
        self.assertEqual(embeddings.shape[0], 4)
    
    def test_get_embedding_dim(self) -> None:
        """Test getting embedding dimension."""
        dim = self.embedder.get_embedding_dim()
        self.assertEqual(dim, 384)


class TestEmbeddingCache(unittest.TestCase):
    """Test EmbeddingCache."""
    
    def setUp(self) -> None:
        """Initialize cache."""
        self.cache = EmbeddingCache()
    
    def test_set_and_get(self) -> None:
        """Test setting and getting embeddings."""
        text = "Test text"
        embedding = np.array([1.0, 2.0, 3.0])
        
        self.cache.set(text, embedding)
        cached = self.cache.get(text)
        
        np.testing.assert_array_equal(cached, embedding)
    
    def test_get_nonexistent(self) -> None:
        """Test getting nonexistent embedding."""
        result = self.cache.get("nonexistent")
        self.assertIsNone(result)
    
    def test_clear_cache(self) -> None:
        """Test clearing cache."""
        self.cache.set("text1", np.array([1.0, 2.0]))
        self.cache.set("text2", np.array([3.0, 4.0]))
        
        self.assertEqual(self.cache.size(), 2)
        
        self.cache.clear()
        self.assertEqual(self.cache.size(), 0)


if __name__ == "__main__":
    unittest.main()
