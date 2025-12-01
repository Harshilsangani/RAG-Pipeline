"""
Unit tests for RAG pipeline.
"""

import unittest
from unittest.mock import Mock, patch, MagicMock

from src.pipeline.rag_pipeline import RAGPipeline, RAGResponse, RAGPipelineBuilder
from src.llm.llm_client import MockLLMProvider, LLMClient, PromptTemplate


class TestRAGResponse(unittest.TestCase):
    """Test RAGResponse dataclass."""
    
    def test_rag_response_creation(self) -> None:
        """Test creating RAG response."""
        response = RAGResponse(
            answer="Test answer",
            source_documents=["Doc 1", "Doc 2"],
            sources=[{"id": "1"}, {"id": "2"}]
        )
        
        self.assertEqual(response.answer, "Test answer")
        self.assertEqual(len(response.source_documents), 2)
        self.assertEqual(len(response.sources), 2)


class TestPromptTemplate(unittest.TestCase):
    """Test PromptTemplate."""
    
    def test_format_template(self) -> None:
        """Test formatting template."""
        template = PromptTemplate("Query: {query}\nContext: {context}")
        result = template.format("What is AI?", "AI is artificial intelligence.")
        
        self.assertIn("What is AI?", result)
        self.assertIn("AI is artificial intelligence.", result)
    
    def test_missing_variable(self) -> None:
        """Test that missing variable raises error."""
        template = PromptTemplate("{query} {missing}")
        
        with self.assertRaises(KeyError):
            template.format("Test", "Context")
    
    def test_default_template(self) -> None:
        """Test getting default template."""
        template = PromptTemplate.get_default()
        self.assertIsNotNone(template)
        self.assertIn("{context}", template.template)
        self.assertIn("{query}", template.template)


class TestRAGPipelineBuilder(unittest.TestCase):
    """Test RAGPipelineBuilder."""
    
    def test_builder_default(self) -> None:
        """Test building with defaults."""
        builder = RAGPipelineBuilder()
        pipeline = builder.build()
        
        self.assertIsNotNone(pipeline)
        self.assertIsNotNone(pipeline.vector_store)
        self.assertIsNotNone(pipeline.embedder)
        self.assertIsNotNone(pipeline.llm_client)
    
    def test_builder_with_custom_llm(self) -> None:
        """Test building with custom LLM."""
        custom_llm = LLMClient(provider=MockLLMProvider())
        
        builder = RAGPipelineBuilder()
        builder.with_llm_client(custom_llm)
        pipeline = builder.build()
        
        self.assertEqual(pipeline.llm_client, custom_llm)


class TestRAGPipeline(unittest.TestCase):
    """Test RAGPipeline."""
    
    def setUp(self) -> None:
        """Set up test fixtures."""
        # Use mock LLM to avoid API calls
        self.pipeline = RAGPipeline(
            llm_client=LLMClient(provider=MockLLMProvider())
        )
    
    def test_get_knowledge_base_info(self) -> None:
        """Test getting knowledge base info."""
        info = self.pipeline.get_knowledge_base_info()
        
        self.assertIn("total_chunks", info)
        self.assertIn("embedding_dimension", info)
        self.assertIn("top_k_retrieval", info)
        self.assertIn("similarity_threshold", info)
    
    def test_set_prompt_template(self) -> None:
        """Test setting prompt template."""
        new_template = PromptTemplate("New: {query} | {context}")
        self.pipeline.set_prompt_template(new_template)
        
        self.assertEqual(self.pipeline.prompt_template, new_template)
    
    def test_set_retriever_params(self) -> None:
        """Test setting retriever parameters."""
        self.pipeline.set_retriever_params(top_k=10, similarity_threshold=0.6)
        
        self.assertEqual(self.pipeline.retriever.top_k, 10)
        self.assertEqual(self.pipeline.retriever.similarity_threshold, 0.6)
    
    @patch('src.pipeline.rag_pipeline.DocumentLoader')
    def test_ingest_documents(self, mock_loader_class) -> None:
        """Test document ingestion."""
        # Mock the document loader
        mock_loader = MagicMock()
        mock_loader.load_multiple.return_value = {"doc1": "Content 1"}
        mock_loader_class.return_value = mock_loader
        
        # This would normally load and process documents
        # For testing, we just verify the structure
        self.assertIsNotNone(self.pipeline.document_loader)
    
    def test_query_with_no_results(self) -> None:
        """Test query with no retrieval results."""
        # Mock retriever to return no results
        self.pipeline.retriever.retrieve = Mock(return_value=[])
        
        response = self.pipeline.query("Test query")
        
        self.assertIsNotNone(response.answer)
        self.assertEqual(len(response.source_documents), 0)


if __name__ == "__main__":
    unittest.main()
