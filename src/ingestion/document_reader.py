"""
Document reader module for loading various document formats.
Supports PDF, TXT, and Markdown files.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

from utils.logger import get_logger

logger = get_logger(__name__)


class DocumentReader(ABC):
    """
    Abstract base class for document readers.
    Follows the Strategy pattern for different document formats.
    """
    
    @abstractmethod
    def read(self, file_path: str) -> str:
        """
        Read document and return its content.
        
        Args:
            file_path: Path to the document
            
        Returns:
            str: Document content
        """
        pass
    
    @abstractmethod
    def validate(self, file_path: str) -> bool:
        """
        Validate if the file is readable by this reader.
        
        Args:
            file_path: Path to validate
            
        Returns:
            bool: True if readable
        """
        pass


class TextDocumentReader(DocumentReader):
    """Reader for plain text files."""
    
    def read(self, file_path: str) -> str:
        """
        Read a text file.
        
        Args:
            file_path: Path to text file
            
        Returns:
            str: File content
            
        Raises:
            FileNotFoundError: If file doesn't exist
            IOError: If file cannot be read
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            logger.info(f"Successfully read text file: {file_path}")
            return content
        except FileNotFoundError:
            logger.error(f"Text file not found: {file_path}")
            raise
        except Exception as e:
            logger.error(f"Error reading text file {file_path}: {str(e)}")
            raise IOError(f"Cannot read text file: {str(e)}")
    
    def validate(self, file_path: str) -> bool:
        """Validate if file is a text file."""
        return Path(file_path).suffix.lower() in ['.txt', '.text']


class MarkdownDocumentReader(DocumentReader):
    """Reader for Markdown files."""
    
    def read(self, file_path: str) -> str:
        """
        Read a Markdown file.
        
        Args:
            file_path: Path to Markdown file
            
        Returns:
            str: File content
            
        Raises:
            FileNotFoundError: If file doesn't exist
            IOError: If file cannot be read
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            logger.info(f"Successfully read markdown file: {file_path}")
            return content
        except FileNotFoundError:
            logger.error(f"Markdown file not found: {file_path}")
            raise
        except Exception as e:
            logger.error(f"Error reading markdown file {file_path}: {str(e)}")
            raise IOError(f"Cannot read markdown file: {str(e)}")
    
    def validate(self, file_path: str) -> bool:
        """Validate if file is a markdown file."""
        return Path(file_path).suffix.lower() in ['.md', '.markdown']


class PDFDocumentReader(DocumentReader):
    """Reader for PDF files."""
    
    def read(self, file_path: str) -> str:
        """
        Read a PDF file.
        
        Args:
            file_path: Path to PDF file
            
        Returns:
            str: Extracted text content
            
        Raises:
            FileNotFoundError: If file doesn't exist
            IOError: If file cannot be read
        """
        try:
            import PyPDF2
            text = []
            
            with open(file_path, 'rb') as f:
                pdf_reader = PyPDF2.PdfReader(f)
                for page in pdf_reader.pages:
                    text.append(page.extract_text())
            
            content = '\n'.join(text)
            logger.info(f"Successfully read PDF file: {file_path}")
            return content
        except ImportError:
            logger.error("PyPDF2 not installed. Install with: pip install PyPDF2")
            raise ImportError("PyPDF2 is required for PDF reading")
        except FileNotFoundError:
            logger.error(f"PDF file not found: {file_path}")
            raise
        except Exception as e:
            logger.error(f"Error reading PDF file {file_path}: {str(e)}")
            raise IOError(f"Cannot read PDF file: {str(e)}")
    
    def validate(self, file_path: str) -> bool:
        """Validate if file is a PDF file."""
        return Path(file_path).suffix.lower() == '.pdf'


class DocumentReaderFactory:
    """
    Factory pattern implementation for creating appropriate document readers.
    Simplifies reader instantiation and selection.
    """
    
    _readers: dict[str, DocumentReader] = {
        'pdf': PDFDocumentReader(),
        'txt': TextDocumentReader(),
        'md': MarkdownDocumentReader(),
    }
    
    @classmethod
    def get_reader(cls, file_path: str) -> DocumentReader:
        """
        Get the appropriate reader for a file.
        
        Args:
            file_path: Path to file
            
        Returns:
            DocumentReader: Appropriate reader instance
            
        Raises:
            ValueError: If file format is not supported
        """
        file_ext = Path(file_path).suffix.lower().lstrip('.')
        
        # Try to find a matching reader
        for reader in cls._readers.values():
            if reader.validate(file_path):
                logger.debug(f"Selected reader for file: {file_path}")
                return reader
        
        raise ValueError(f"Unsupported file format: {file_ext}")
    
    @classmethod
    def register_reader(cls, file_ext: str, reader: DocumentReader) -> None:
        """
        Register a custom document reader.
        
        Args:
            file_ext: File extension (e.g., 'pdf', 'txt')
            reader: DocumentReader instance
        """
        cls._readers[file_ext] = reader
        logger.info(f"Registered reader for extension: {file_ext}")


class DocumentLoader:
    """
    High-level document loader that uses the factory to load various formats.
    Implements the Facade pattern for simplified document loading.
    """
    
    def __init__(self) -> None:
        """Initialize the document loader."""
        self.factory = DocumentReaderFactory()
        self.logger = get_logger(__name__)
    
    def load(self, file_path: str) -> str:
        """
        Load a document from file.
        
        Args:
            file_path: Path to document
            
        Returns:
            str: Document content
            
        Raises:
            ValueError: If file format not supported
            IOError: If file cannot be read
        """
        reader = self.factory.get_reader(file_path)
        return reader.read(file_path)
    
    def load_multiple(self, file_paths: list[str]) -> dict[str, str]:
        """
        Load multiple documents.
        
        Args:
            file_paths: List of file paths
            
        Returns:
            dict: Mapping of file paths to content
        """
        documents = {}
        for file_path in file_paths:
            try:
                documents[file_path] = self.load(file_path)
                self.logger.info(f"Loaded document: {file_path}")
            except Exception as e:
                self.logger.error(f"Failed to load {file_path}: {str(e)}")
        
        return documents
