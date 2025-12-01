"""
Vector store wrapper for ChromaDB.
Handles storage and retrieval of embeddings.
"""

from typing import Optional, Any
import numpy as np

from config.settings import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)


class VectorStore:
    """
    Wrapper around ChromaDB for vector storage and retrieval.
    Provides a clean interface for embedding storage.
    """
    
    def __init__(self, collection_name: str = "documents", persist_dir: Optional[str] = None) -> None:
        """
        Initialize the vector store.
        
        Args:
            collection_name: Name of the collection
            persist_dir: Directory for persistent storage (uses settings if None)
        """
        try:
            import chromadb
            self.chromadb = chromadb
        except ImportError:
            logger.error("chromadb not installed. Install with: pip install chromadb")
            raise ImportError("chromadb is required for vector storage")
        
        settings = get_settings()
        self.persist_dir = persist_dir or str(settings.vector_store_dir)
        self.collection_name = collection_name
        
        # Initialize ChromaDB client
        try:
            self.client = chromadb.PersistentClient(path=self.persist_dir)
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            logger.info(f"Initialized VectorStore with collection: {collection_name}")
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB: {str(e)}")
            raise
    
    def add(
        self,
        ids: list[str],
        documents: list[str],
        embeddings: list[list[float]],
        metadatas: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        """
        Add vectors to the store.
        
        Args:
            ids: Unique identifiers for documents
            documents: Document texts
            embeddings: Embedding vectors
            metadatas: Optional metadata for each document
        """
        if len(ids) != len(documents) or len(ids) != len(embeddings):
            raise ValueError("ids, documents, and embeddings must have same length")
        
        try:
            self.collection.add(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas or [{}] * len(ids),
            )
            logger.info(f"Added {len(ids)} vectors to collection: {self.collection_name}")
        except Exception as e:
            logger.error(f"Failed to add vectors: {str(e)}")
            raise
    
    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        where: Optional[dict] = None,
    ) -> dict[str, Any]:
        """
        Search for similar vectors.
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            where: Optional filter conditions
            
        Returns:
            dict: Search results with ids, documents, distances, and metadatas
        """
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=where,
                include=["documents", "distances", "metadatas"]
            )
            logger.debug(f"Search returned {len(results['ids'][0])} results")
            return results
        except Exception as e:
            logger.error(f"Search failed: {str(e)}")
            raise
    
    def delete(self, ids: list[str]) -> None:
        """
        Delete documents from the store.
        
        Args:
            ids: Document IDs to delete
        """
        try:
            self.collection.delete(ids=ids)
            logger.info(f"Deleted {len(ids)} documents from collection")
        except Exception as e:
            logger.error(f"Failed to delete documents: {str(e)}")
            raise
    
    def clear(self) -> None:
        """Clear the collection."""
        try:
            # Get all IDs and delete them
            data = self.collection.get()
            if data['ids']:
                self.collection.delete(ids=data['ids'])
            logger.info(f"Cleared collection: {self.collection_name}")
        except Exception as e:
            logger.error(f"Failed to clear collection: {str(e)}")
            raise
    
    def count(self) -> int:
        """
        Get number of vectors in collection.
        
        Returns:
            int: Number of documents
        """
        try:
            return self.collection.count()
        except Exception as e:
            logger.error(f"Failed to get collection count: {str(e)}")
            return 0
    
    def get_all(self) -> dict[str, Any]:
        """
        Get all documents from collection.
        
        Returns:
            dict: All documents with metadata
        """
        try:
            return self.collection.get(include=["documents", "metadatas"])
        except Exception as e:
            logger.error(f"Failed to get all documents: {str(e)}")
            return {"ids": [], "documents": [], "metadatas": []}


class VectorStoreManager:
    """
    Manager for multiple vector stores.
    Implements Singleton pattern for global vector store access.
    """
    
    _instance: Optional['VectorStoreManager'] = None
    _stores: dict[str, VectorStore] = {}
    
    def __new__(cls) -> 'VectorStoreManager':
        """Implement singleton pattern."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def get_store(self, name: str = "default") -> VectorStore:
        """
        Get or create a vector store.
        
        Args:
            name: Name of the store
            
        Returns:
            VectorStore: Vector store instance
        """
        if name not in self._stores:
            self._stores[name] = VectorStore(collection_name=name)
            logger.info(f"Created new vector store: {name}")
        return self._stores[name]
    
    def remove_store(self, name: str) -> None:
        """
        Remove a vector store.
        
        Args:
            name: Name of store to remove
        """
        if name in self._stores:
            del self._stores[name]
            logger.info(f"Removed vector store: {name}")
    
    def list_stores(self) -> list[str]:
        """
        List all available stores.
        
        Returns:
            list: Store names
        """
        return list(self._stores.keys())


def get_vector_store(name: str = "default") -> VectorStore:
    """
    Convenience function to get a vector store.
    
    Args:
        name: Store name
        
    Returns:
        VectorStore: Vector store instance
    """
    manager = VectorStoreManager()
    return manager.get_store(name)
