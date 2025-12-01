"""
Configuration settings for the RAG pipeline.
Implements the Singleton pattern to ensure a single configuration instance.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class Settings:
    """
    Central configuration class for all RAG pipeline parameters.
    
    Attributes:
        chunk_size: Number of characters per chunk
        chunk_overlap: Number of overlapping characters between chunks
        embedding_model: HuggingFace model name for embeddings
        llm_model: LLM model to use (gpt-4, gpt-3.5-turbo, groq, etc.)
        llm_api_key: API key for LLM provider
        vector_store_dir: Directory to store ChromaDB embeddings
        top_k: Number of top documents to retrieve
        temperature: LLM temperature for generation
        max_tokens: Maximum tokens for LLM response
    """
    
    # Chunking parameters
    chunk_size: int = 512
    chunk_overlap: int = 128
    
    # Embedding parameters
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384
    
    # LLM parameters
    llm_model: str = "gemini-2.5-flash"
    llm_api_key: str ="AIzaSyCgrS_31Yb6_R5eOZzodWST_isUcYCCxEE"
    llm_provider: str = "gemini"  # gemini
    temperature: float = 0.7
    max_tokens: int = 1024
    
    # Retrieval parameters
    top_k: int = 5
    similarity_threshold: float = 0.5
    
    # Storage paths
    vector_store_dir: Path = field(default_factory=lambda: Path("./chroma_db"))
    data_dir: Path = field(default_factory=lambda: Path("./data"))
    logs_dir: Path = field(default_factory=lambda: Path("./logs"))
    
    # System parameters
    use_gpu: bool = False
    debug_mode: bool = False
    
    def __post_init__(self) -> None:
        """Ensure all path directories exist."""
        self.vector_store_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)


class SettingsSingleton:
    """
    Singleton pattern implementation for Settings.
    Ensures only one instance of Settings exists throughout the application.
    """
    
    _instance: Optional[Settings] = None
    
    @classmethod
    def get_instance(cls) -> Settings:
        """
        Get or create the Settings singleton instance.
        
        Returns:
            Settings: The singleton Settings instance
        """
        if cls._instance is None:
            cls._instance = Settings()
        return cls._instance
    
    @classmethod
    def reset(cls) -> None:
        """Reset the singleton (useful for testing)."""
        cls._instance = None


# Export a convenience function to get settings
def get_settings() -> Settings:
    """
    Convenience function to get the global Settings instance.
    
    Returns:
        Settings: The singleton Settings instance
    """
    return SettingsSingleton.get_instance()
