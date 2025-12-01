"""
Embedding generation module using HuggingFace transformers.
Generates dense vector embeddings for text chunks.
"""

from abc import ABC, abstractmethod
from typing import Optional
import numpy as np

from config.settings import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)


class EmbeddingProvider(ABC):
    """
    Abstract base class for embedding providers.
    Strategy pattern for different embedding models.
    """
    
    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """
        Generate embeddings for texts.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            np.ndarray: Array of shape (len(texts), embedding_dim)
        """
        pass
    
    @abstractmethod
    def get_embedding_dim(self) -> int:
        """
        Get the dimension of embeddings.
        
        Returns:
            int: Embedding dimension
        """
        pass


class HuggingFaceEmbeddingProvider(EmbeddingProvider):
    """
    Embedding provider using HuggingFace sentence transformers.
    """
    
    def __init__(self, model_name: Optional[str] = None) -> None:
        """
        Initialize HuggingFace embedding provider.
        
        Args:
            model_name: Name of the HuggingFace model (uses settings if None)
        """
        settings = get_settings()
        self.model_name = model_name or settings.embedding_model
        
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name)
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
            logger.info(f"Loaded HuggingFace model: {self.model_name}")
        except ImportError:
            logger.error("sentence-transformers not installed. Install with: pip install sentence-transformers")
            raise ImportError("sentence-transformers is required for embeddings")
        except Exception as e:
            logger.error(f"Failed to load embedding model {self.model_name}: {str(e)}")
            raise
    
    def embed(self, texts: list[str]) -> np.ndarray:
        """
        Generate embeddings using SentenceTransformer.
        
        Args:
            texts: List of text strings
            
        Returns:
            np.ndarray: Embeddings array
        """
        if not texts:
            logger.warning("Empty text list provided to embed")
            return np.array([])
        
        try:
            embeddings = self.model.encode(texts, convert_to_numpy=True)
            logger.debug(f"Generated embeddings for {len(texts)} texts")
            return embeddings
        except Exception as e:
            logger.error(f"Error generating embeddings: {str(e)}")
            raise
    
    def get_embedding_dim(self) -> int:
        """Get embedding dimension."""
        return self.embedding_dim


class MockEmbeddingProvider(EmbeddingProvider):
    """
    Mock embedding provider for testing.
    Returns random embeddings of fixed dimension.
    """
    
    def __init__(self, embedding_dim: int = 384) -> None:
        """
        Initialize mock provider.
        
        Args:
            embedding_dim: Dimension of mock embeddings
        """
        self.embedding_dim = embedding_dim
        logger.info(f"Initialized mock embedding provider with dim={embedding_dim}")
    
    def embed(self, texts: list[str]) -> np.ndarray:
        """Generate random mock embeddings."""
        if not texts:
            return np.array([])
        
        embeddings = np.random.randn(len(texts), self.embedding_dim).astype(np.float32)
        logger.debug(f"Generated mock embeddings for {len(texts)} texts")
        return embeddings
    
    def get_embedding_dim(self) -> int:
        """Get embedding dimension."""
        return self.embedding_dim


class DocumentEmbedder:
    """
    High-level interface for generating embeddings.
    Manages the embedding provider and batch processing.
    """
    
    def __init__(
        self,
        provider: Optional[EmbeddingProvider] = None,
        batch_size: int = 32,
    ) -> None:
        """
        Initialize the document embedder.
        
        Args:
            provider: EmbeddingProvider instance (creates HuggingFace if None)
            batch_size: Batch size for processing
        """
        if provider is None:
            provider = HuggingFaceEmbeddingProvider()
        
        self.provider = provider
        self.batch_size = batch_size
        logger.info(f"Initialized DocumentEmbedder with batch_size={batch_size}")
    
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """
        Embed multiple texts with batching.
        
        Args:
            texts: List of texts to embed
            
        Returns:
            np.ndarray: Embeddings for all texts
        """
        if not texts:
            logger.warning("Empty text list provided")
            return np.array([])
        
        all_embeddings = []
        
        # Process in batches
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            embeddings = self.provider.embed(batch)
            all_embeddings.append(embeddings)
        
        result = np.vstack(all_embeddings) if all_embeddings else np.array([])
        logger.info(f"Generated embeddings for {len(texts)} texts in {len(all_embeddings)} batches")
        return result
    
    def embed_single(self, text: str) -> np.ndarray:
        """
        Embed a single text.
        
        Args:
            text: Text to embed
            
        Returns:
            np.ndarray: 1D embedding vector
        """
        embeddings = self.embed_texts([text])
        return embeddings[0] if len(embeddings) > 0 else np.array([])
    
    def get_embedding_dim(self) -> int:
        """
        Get the embedding dimension.
        
        Returns:
            int: Dimension of embeddings
        """
        return self.provider.get_embedding_dim()


class EmbeddingCache:
    """
    Simple cache for embeddings to avoid recomputing.
    Useful when processing same texts multiple times.
    """
    
    def __init__(self) -> None:
        """Initialize embedding cache."""
        self._cache: dict[str, np.ndarray] = {}
        logger.debug("Initialized EmbeddingCache")
    
    def get(self, text: str) -> Optional[np.ndarray]:
        """
        Get cached embedding.
        
        Args:
            text: Text to look up
            
        Returns:
            np.ndarray: Cached embedding or None
        """
        return self._cache.get(text)
    
    def set(self, text: str, embedding: np.ndarray) -> None:
        """
        Cache an embedding.
        
        Args:
            text: Text key
            embedding: Embedding vector
        """
        self._cache[text] = embedding
    
    def clear(self) -> None:
        """Clear the cache."""
        self._cache.clear()
        logger.debug("Cleared EmbeddingCache")
    
    def size(self) -> int:
        """Get cache size."""
        return len(self._cache)
