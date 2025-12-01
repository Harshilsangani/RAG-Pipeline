"""
Main RAG pipeline orchestration.
Brings together all components for end-to-end RAG workflow.
"""

from typing import Optional, List as ListType
from dataclasses import dataclass
from config.settings import get_settings
from ingestion.document_reader import DocumentLoader
from ingestion.chunker import DocumentChunker
from ingestion.embedder import DocumentEmbedder
from vectorstore.chroma_store import VectorStore, get_vector_store
from retriever.retriever import Retriever, SearchResult
from llm.llm_client import LLMClient, PromptTemplate
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class RAGResponse:
    """
    Response from the RAG pipeline.
    
    Attributes:
        answer: Generated answer
        source_documents: Retrieved source documents
        sources: Document metadata
    """
    answer: str
    source_documents: ListType[str]
    sources: ListType[dict]


class RAGPipeline:
    """
    Complete Retrieval-Augmented Generation pipeline.
    Orchestrates document loading, chunking, embedding, retrieval, and generation.
    """
    
    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        embedder: Optional[DocumentEmbedder] = None,
        llm_client: Optional[LLMClient] = None,
        prompt_template: Optional[PromptTemplate] = None,
    ) -> None:
        """
        Initialize RAG pipeline.
        
        Args:
            vector_store: VectorStore instance (creates default if None)
            embedder: DocumentEmbedder (creates default if None)
            llm_client: LLMClient (creates default if None)
            prompt_template: PromptTemplate (uses default if None)
        """
        settings = get_settings()
        
        self.vector_store = vector_store or get_vector_store()
        self.embedder = embedder or DocumentEmbedder()
        self.llm_client = llm_client or LLMClient()
        self.prompt_template = prompt_template or PromptTemplate.get_default()
        
        self.document_loader = DocumentLoader()
        self.chunker = DocumentChunker()
        self.retriever = Retriever(self.vector_store, self.embedder)
        
        logger.info("Initialized RAG Pipeline")
    
    def ingest_documents(self, file_paths: ListType[str]) -> int:
        """
        Ingest documents into the pipeline.
        
        Args:
            file_paths: List of file paths to ingest
            
        Returns:
            int: Number of chunks created
        """
        logger.info(f"Starting ingestion of {len(file_paths)} documents")
        
        try:
            # Load documents
            documents = self.document_loader.load_multiple(file_paths)
            logger.info(f"Loaded {len(documents)} documents")
            
            # Chunk documents
            chunks = self.chunker.chunk_multiple(documents)
            logger.info(f"Created {len(chunks)} chunks")
            
            # Generate embeddings
            chunk_texts = [chunk.content for chunk in chunks]
            embeddings = self.embedder.embed_texts(chunk_texts)
            
            # Store in vector store
            ids = [f"chunk_{i}" for i in range(len(chunks))]
            self.vector_store.add(
                ids=ids,
                documents=chunk_texts,
                embeddings=embeddings.tolist(),
                metadatas=[chunk.metadata for chunk in chunks],
            )
            
            logger.info(f"Successfully ingested {len(chunks)} chunks")
            return len(chunks)
        
        except Exception as e:
            logger.error(f"Ingestion failed: {str(e)}")
            raise
    
    def query(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> RAGResponse:
        """
        Query the RAG pipeline.
        
        Args:
            query: User query
            top_k: Number of context documents to retrieve
            
        Returns:
            RAGResponse: Generated answer with sources
        """
        logger.info(f"Processing query: {query[:100]}...")
        
        try:
            # Set top_k if provided
            if top_k:
                self.retriever.set_top_k(top_k)
            
            # Retrieve relevant documents
            search_results: ListType[SearchResult] = self.retriever.retrieve(query)
            
            if not search_results:
                logger.warning("No relevant documents found")
                return RAGResponse(
                    answer="No relevant context found to answer this question.",
                    source_documents=[],
                    sources=[],
                )
            
            # Combine context
            context = "\n\n".join([
                f"[Document {i+1}]\n{result.document}"
                for i, result in enumerate(search_results)
            ])
            
            # Generate prompt
            prompt = self.prompt_template.format(query=query, context=context)
            
            # Generate answer
            answer = self.llm_client.generate(prompt)
            
            # Prepare response
            response = RAGResponse(
                answer=answer,
                source_documents=[result.document for result in search_results],
                sources=[result.metadata for result in search_results],
            )
            
            logger.info("Query processing completed successfully")
            return response
        
        except Exception as e:
            logger.error(f"Query processing failed: {str(e)}")
            raise
    
    def batch_query(self, queries: ListType[str]) -> ListType[RAGResponse]:
        """
        Process multiple queries.
        
        Args:
            queries: List of queries
            
        Returns:
            list[RAGResponse]: List of responses
        """
        responses = []
        for query in queries:
            responses.append(self.query(query))
        
        logger.info(f"Processed batch of {len(queries)} queries")
        return responses
    
    def clear_knowledge_base(self) -> None:
        """Clear all stored documents."""
        try:
            self.vector_store.clear()
            logger.info("Cleared knowledge base")
        except Exception as e:
            logger.error(f"Failed to clear knowledge base: {str(e)}")
            raise
    
    def get_knowledge_base_info(self) -> dict:
        """
        Get information about the knowledge base.
        
        Returns:
            dict: Knowledge base statistics
        """
        count = self.vector_store.count()
        embedding_dim = self.embedder.get_embedding_dim()
        
        info = {
            "total_chunks": count,
            "embedding_dimension": embedding_dim,
            "top_k_retrieval": self.retriever.top_k,
            "similarity_threshold": self.retriever.similarity_threshold,
        }
        
        logger.info(f"Knowledge base info: {info}")
        return info
    
    def set_prompt_template(self, template: PromptTemplate) -> None:
        """
        Update the prompt template.
        
        Args:
            template: New PromptTemplate
        """
        self.prompt_template = template
        logger.info("Updated prompt template")
    
    def set_retriever_params(self, top_k: int, similarity_threshold: float) -> None:
        """
        Update retriever parameters.
        
        Args:
            top_k: Number of documents to retrieve
            similarity_threshold: Minimum similarity score
        """
        self.retriever.set_top_k(top_k)
        self.retriever.set_similarity_threshold(similarity_threshold)
        logger.info(f"Updated retriever params: top_k={top_k}, threshold={similarity_threshold}")


class RAGPipelineBuilder:
    """
    Builder pattern for constructing RAG pipelines.
    Provides fluent interface for configuration.
    """
    
    def __init__(self) -> None:
        """Initialize builder."""
        self.vector_store: Optional[VectorStore] = None
        self.embedder: Optional[DocumentEmbedder] = None
        self.llm_client: Optional[LLMClient] = None
        self.prompt_template: Optional[PromptTemplate] = None
    
    def with_vector_store(self, vector_store: VectorStore) -> 'RAGPipelineBuilder':
        """Set vector store."""
        self.vector_store = vector_store
        return self
    
    def with_embedder(self, embedder: DocumentEmbedder) -> 'RAGPipelineBuilder':
        """Set embedder."""
        self.embedder = embedder
        return self
    
    def with_llm_client(self, llm_client: LLMClient) -> 'RAGPipelineBuilder':
        """Set LLM client."""
        self.llm_client = llm_client
        return self
    
    def with_prompt_template(self, template: PromptTemplate) -> 'RAGPipelineBuilder':
        """Set prompt template."""
        self.prompt_template = template
        return self
    
    def build(self) -> RAGPipeline:
        """
        Build the RAG pipeline.
        
        Returns:
            RAGPipeline: Constructed pipeline
        """
        return RAGPipeline(
            vector_store=self.vector_store,
            embedder=self.embedder,
            llm_client=self.llm_client,
            prompt_template=self.prompt_template,
        )
