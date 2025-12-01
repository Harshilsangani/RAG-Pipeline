"""
LLM client wrapper for multiple LLM providers.
Provides unified interface for Google Gemini and other models.
"""

from abc import ABC, abstractmethod
from typing import Optional
import os

from config.settings import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)


class LLMProvider(ABC):
    """
    Abstract base class for LLM providers.
    Strategy pattern for different LLM services.
    """
    
    @abstractmethod
    def generate(self, prompt: str, temperature: Optional[float] = None) -> str:
        """
        Generate text from prompt.
        
        Args:
            prompt: Input prompt
            temperature: Sampling temperature
            
        Returns:
            str: Generated text
        """
        pass


class GeminiProvider(LLMProvider):
    """Google Gemini API provider."""
    
    def __init__(self, model: str = "gemini-pro", api_key: Optional[str] = None) -> None:
        """
        Initialize Gemini provider.
        
        Args:
            model: Model name (e.g., gemini-pro, gemini-1.5-pro)
            api_key: API key (uses env if None)
        """
        try:
            import google.generativeai as genai
            self.genai = genai
        except ImportError:
            logger.error("google-generativeai not installed. Install with: pip install google-generativeai")
            raise ImportError("google-generativeai is required for Gemini provider")
        
        self.model = model
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        
        if not self.api_key:
            logger.error("No Gemini API key found. Set GEMINI_API_KEY environment variable.")
            raise ValueError("Gemini API key is required. Set GEMINI_API_KEY environment variable.")
        
        self.genai.configure(api_key=self.api_key)
        logger.info(f"Initialized Gemini provider with model: {model}")
    
    def generate(self, prompt: str, temperature: Optional[float] = None) -> str:
        """Generate text using Gemini API."""
        try:
            model = self.genai.GenerativeModel(self.model)
            
            generation_config = self.genai.types.GenerationConfig(
                temperature=temperature or 0.7,
                max_output_tokens=1024,
            )
            
            response = model.generate_content(
                prompt,
                generation_config=generation_config
            )
            
            return response.text
        except Exception as e:
            logger.error(f"Gemini generation failed: {str(e)}")
            raise


class MockLLMProvider(LLMProvider):
    """Mock LLM provider for testing."""
    
    def __init__(self) -> None:
        """Initialize mock provider."""
        logger.info("Initialized mock LLM provider")
    
    def generate(self, prompt: str, temperature: Optional[float] = None) -> str:
        """Return mock response."""
        return f"Mock response to: {prompt[:50]}..." if len(prompt) > 50 else f"Mock response to: {prompt}"


class LLMClient:
    """
    High-level LLM client wrapper.
    Manages provider selection and response generation.
    """
    
    def __init__(self, provider: Optional[LLMProvider] = None) -> None:
        """
        Initialize LLM client.
        
        Args:
            provider: LLMProvider instance (creates default if None)
        """
        if provider is None:
            settings = get_settings()
            provider = self._create_provider(settings.llm_provider, settings.llm_model)
        
        self.provider = provider
        logger.info(f"Initialized LLMClient with provider: {type(provider).__name__}")
    
    def _create_provider(self, provider_name: str, model: str) -> LLMProvider:
        """
        Create provider based on name.
        
        Args:
            provider_name: Provider name (gemini, mock, etc.)
            model: Model name
            
        Returns:
            LLMProvider: Appropriate provider instance
            
        Raises:
            ValueError: If provider not recognized
        """
        provider_name = provider_name.lower()
        
        if provider_name == "gemini":
            return GeminiProvider(model)
        elif provider_name == "mock":
            return MockLLMProvider()
        else:
            raise ValueError(f"Unknown LLM provider: {provider_name}")
    
    def generate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_retries: int = 3,
    ) -> str:
        """
        Generate text with retry logic.
        
        Args:
            prompt: Input prompt
            temperature: Sampling temperature
            max_retries: Maximum retry attempts
            
        Returns:
            str: Generated text
        """
        for attempt in range(max_retries):
            try:
                response = self.provider.generate(prompt, temperature)
                logger.debug(f"Generation successful on attempt {attempt + 1}")
                return response
            except Exception as e:
                if attempt < max_retries - 1:
                    logger.warning(f"Attempt {attempt + 1} failed: {str(e)}. Retrying...")
                else:
                    logger.error(f"All {max_retries} attempts failed")
                    raise
        
        return ""
    
    def set_provider(self, provider: LLMProvider) -> None:
        """
        Switch to a different provider.
        
        Args:
            provider: New provider instance
        """
        self.provider = provider
        logger.info(f"Switched to provider: {type(provider).__name__}")


class PromptTemplate:
    """
    Template for formatting RAG prompts.
    Handles context injection and formatting.
    """
    
    def __init__(self, template: str) -> None:
        """
        Initialize prompt template.
        
        Args:
            template: Template string with placeholders
                     {context} - for retrieved context
                     {query} - for user query
        """
        self.template = template
        logger.debug(f"Initialized PromptTemplate")
    
    def format(self, query: str, context: str) -> str:
        """
        Format the template with query and context.
        
        Args:
            query: User query
            context: Retrieved context
            
        Returns:
            str: Formatted prompt
        """
        try:
            prompt = self.template.format(query=query, context=context)
            return prompt
        except KeyError as e:
            logger.error(f"Missing template variable: {str(e)}")
            raise
    
    @staticmethod
    def get_default() -> 'PromptTemplate':
        """Get default RAG prompt template."""
        template = """You are an AI assistant that answers questions based on provided context.

Context:
{context}

Question: {query}

Answer based on the provided context. If you cannot answer from the context, say so."""
        
        return PromptTemplate(template)
    
    @staticmethod
    def get_summarization_template() -> 'PromptTemplate':
        """Get template for summarization."""
        template = """Summarize the following context in a concise way:

Context:
{context}

Summary:"""
        
        return PromptTemplate(template)
