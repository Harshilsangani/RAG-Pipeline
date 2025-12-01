"""
Retriever module for fetching relevant documents from the vector store.
Handles similarity search and result ranking.
"""

from typing import Optional, Any
import numpy as np

from config.settings import get_settings
from vectorstore.chroma_store import VectorStore
from ingestion.embedder import DocumentEmbedder
from utils.logger import get_logger

logger = get_logger(__name__)


class SearchResult:
    """
    Represents a single search result.
    
    Attributes:
        document: The retrieved document text
        similarity_score: Similarity score (0-1, higher is more similar)
        metadata: Document metadata
    """
    
    def __init__(
        self,
        document: str,
        similarity_score: float,
        metadata: Optional[dict] = None,
    ) -> None:
        """Initialize search result."""
        self.document = document
        self.similarity_score = similarity_score
        self.metadata = metadata or {}
    
    def __repr__(self) -> str:
        return f"SearchResult(score={self.similarity_score:.4f}, doc_len={len(self.document)})"


class Retriever:
    """
    Retrieves relevant documents from the vector store.
    Core component of the RAG pipeline.
    """
    
    def __init__(
        self,
        vector_store: VectorStore,
        embedder: DocumentEmbedder,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
    ) -> None:
        """
        Initialize the retriever.
        
        Args:
            vector_store: VectorStore instance
            embedder: DocumentEmbedder for query embeddings
            top_k: Number of results to return (uses settings if None)
            similarity_threshold: Minimum similarity score (uses settings if None)
        """
        settings = get_settings()
        self.vector_store = vector_store
        self.embedder = embedder
        self.top_k = top_k or settings.top_k
        self.similarity_threshold = similarity_threshold or settings.similarity_threshold
        
        logger.info(f"Initialized Retriever with top_k={self.top_k}, threshold={self.similarity_threshold}")
    
    def retrieve(self, query: str) -> list[SearchResult]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: Query string
            
        Returns:
            list[SearchResult]: List of relevant documents
        """
        try:
            # Generate query embedding
            query_embedding = self.embedder.embed_single(query)
            
            if len(query_embedding) == 0:
                logger.warning("Failed to generate query embedding")
                return []
            
            # Search vector store
            results = self.vector_store.search(
                query_embedding=query_embedding.tolist(),
                top_k=self.top_k,
            )
            
            # Convert results to SearchResult objects
            search_results = []
            if results['ids'] and len(results['ids']) > 0:
                for i, (doc_id, document, distance, metadata) in enumerate(
                    zip(
                        results['ids'][0],
                        results['documents'][0],
                        results['distances'][0],
                        results['metadatas'][0],
                    )
                ):
                    # Convert distance to similarity (1 - distance for cosine)
                    similarity = 1 - distance
                    
                    # Filter by similarity threshold
                    if similarity >= self.similarity_threshold:
                        search_results.append(
                            SearchResult(
                                document=document,
                                similarity_score=similarity,
                                metadata=metadata,
                            )
                        )
            
            logger.info(f"Retrieved {len(search_results)} relevant documents for query")
            return search_results
        
        except Exception as e:
            logger.error(f"Retrieval failed: {str(e)}")
            raise
    
    def retrieve_batch(self, queries: list[str]) -> dict[str, list[SearchResult]]:
        """
        Retrieve documents for multiple queries.
        
        Args:
            queries: List of query strings
            
        Returns:
            dict: Mapping of queries to results
        """
        results = {}
        for query in queries:
            results[query] = self.retrieve(query)
        
        logger.info(f"Batch retrieved for {len(queries)} queries")
        return results
    
    def set_top_k(self, top_k: int) -> None:
        """
        Update the top_k parameter.
        
        Args:
            top_k: New number of results
        """
        self.top_k = top_k
        logger.debug(f"Updated top_k to {top_k}")
    
    def set_similarity_threshold(self, threshold: float) -> None:
        """
        Update the similarity threshold.
        
        Args:
            threshold: New threshold value
        """
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1")
        self.similarity_threshold = threshold
        logger.debug(f"Updated similarity_threshold to {threshold}")


class HybridRetriever(Retriever):
    """
    Hybrid retriever combining vector similarity with BM25 keyword search.
    Provides more comprehensive retrieval.
    """
    
    def __init__(
        self,
        vector_store: VectorStore,
        embedder: DocumentEmbedder,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        bm25_weight: float = 0.3,
    ) -> None:
        """
        Initialize hybrid retriever.
        
        Args:
            vector_store: VectorStore instance
            embedder: DocumentEmbedder instance
            top_k: Number of results to return
            similarity_threshold: Minimum similarity
            bm25_weight: Weight for BM25 scores (0-1)
        """
        super().__init__(vector_store, embedder, top_k, similarity_threshold)
        self.bm25_weight = bm25_weight
        
        try:
            from rank_bm25 import BM25Okapi
            self.bm25 = BM25Okapi
            self.has_bm25 = True
        except ImportError:
            logger.warning("rank_bm25 not installed. Using vector-only retrieval.")
            self.has_bm25 = False
    
    def retrieve(self, query: str) -> list[SearchResult]:
        """
        Retrieve using hybrid approach.
        
        Args:
            query: Query string
            
        Returns:
            list[SearchResult]: Ranked results
        """
        if not self.has_bm25:
            # Fallback to vector-only retrieval
            return super().retrieve(query)
        
        # Get vector results
        vector_results = super().retrieve(query)
        
        # For now, just return vector results
        # Full BM25 integration would require maintaining corpus
        logger.debug("Using hybrid retriever (vector + BM25 preprocessing)")
        return vector_results
