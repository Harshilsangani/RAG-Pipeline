"""
Helper utilities for the RAG pipeline.
Contains common utility functions for text processing and validation.
"""

import time
from typing import Callable, TypeVar, Any
from functools import wraps

from src.utils.logger import get_logger

logger = get_logger(__name__)

T = TypeVar('T')


def timing_decorator(func: Callable[..., T]) -> Callable[..., T]:
    """
    Decorator to measure and log function execution time.
    
    Args:
        func: Function to be decorated
        
    Returns:
        Callable: Wrapped function with timing capability
    """
    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> T:
        start_time = time.time()
        result = func(*args, **kwargs)
        elapsed_time = time.time() - start_time
        logger.debug(f"{func.__name__} took {elapsed_time:.4f} seconds")
        return result
    return wrapper


def clean_text(text: str) -> str:
    """
    Clean and normalize text.
    
    Args:
        text: Raw text to clean
        
    Returns:
        str: Cleaned text
    """
    # Remove extra whitespace
    text = ' '.join(text.split())
    return text


def truncate_text(text: str, max_length: int = 500) -> str:
    """
    Truncate text to a maximum length.
    
    Args:
        text: Text to truncate
        max_length: Maximum length
        
    Returns:
        str: Truncated text
    """
    if len(text) > max_length:
        return text[:max_length] + "..."
    return text


def validate_file_path(file_path: str) -> bool:
    """
    Validate if a file path exists and is readable.
    
    Args:
        file_path: Path to validate
        
    Returns:
        bool: True if valid, False otherwise
    """
    from pathlib import Path
    path = Path(file_path)
    return path.exists() and path.is_file()


def chunk_overlap_helper(items: list[T], chunk_size: int, overlap: int) -> list[list[T]]:
    """
    Create overlapping chunks from a list.
    
    Args:
        items: List to chunk
        chunk_size: Size of each chunk
        overlap: Number of overlapping items
        
    Returns:
        list[list[T]]: List of overlapping chunks
    """
    chunks = []
    stride = chunk_size - overlap
    
    for i in range(0, len(items), stride):
        chunk = items[i:i + chunk_size]
        if chunk:
            chunks.append(chunk)
        
        # Break if we've reached the end
        if i + chunk_size >= len(items):
            break
    
    return chunks
