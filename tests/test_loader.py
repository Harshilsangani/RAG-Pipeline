"""
Unit tests for document loader and readers.
"""

import unittest
import tempfile
from pathlib import Path

from src.ingestion.document_reader import (
    DocumentLoader,
    DocumentReaderFactory,
    TextDocumentReader,
)


class TestTextDocumentReader(unittest.TestCase):
    """Test TextDocumentReader."""
    
    def setUp(self) -> None:
        """Create temporary test files."""
        self.temp_dir = tempfile.mkdtemp()
        self.test_file = Path(self.temp_dir) / "test.txt"
        self.test_content = "This is a test document.\nWith multiple lines."
        self.test_file.write_text(self.test_content)
    
    def tearDown(self) -> None:
        """Clean up temporary files."""
        self.test_file.unlink()
        Path(self.temp_dir).rmdir()
    
    def test_read_text_file(self) -> None:
        """Test reading a text file."""
        reader = TextDocumentReader()
        content = reader.read(str(self.test_file))
        self.assertEqual(content, self.test_content)
    
    def test_validate_text_file(self) -> None:
        """Test validation of text files."""
        reader = TextDocumentReader()
        self.assertTrue(reader.validate(str(self.test_file)))
        self.assertFalse(reader.validate("file.pdf"))
    
    def test_read_nonexistent_file(self) -> None:
        """Test reading nonexistent file raises error."""
        reader = TextDocumentReader()
        with self.assertRaises(FileNotFoundError):
            reader.read("nonexistent.txt")


class TestDocumentReaderFactory(unittest.TestCase):
    """Test DocumentReaderFactory."""
    
    def test_get_text_reader(self) -> None:
        """Test getting text reader."""
        factory = DocumentReaderFactory()
        reader = factory.get_reader("document.txt")
        self.assertIsInstance(reader, TextDocumentReader)
    
    def test_unsupported_format(self) -> None:
        """Test unsupported file format."""
        factory = DocumentReaderFactory()
        with self.assertRaises(ValueError):
            factory.get_reader("document.xyz")


class TestDocumentLoader(unittest.TestCase):
    """Test DocumentLoader."""
    
    def setUp(self) -> None:
        """Create temporary test files."""
        self.temp_dir = tempfile.mkdtemp()
        
        # Create test files
        self.file1 = Path(self.temp_dir) / "doc1.txt"
        self.file1.write_text("Content 1")
        
        self.file2 = Path(self.temp_dir) / "doc2.txt"
        self.file2.write_text("Content 2")
    
    def tearDown(self) -> None:
        """Clean up."""
        self.file1.unlink()
        self.file2.unlink()
        Path(self.temp_dir).rmdir()
    
    def test_load_single_document(self) -> None:
        """Test loading a single document."""
        loader = DocumentLoader()
        content = loader.load(str(self.file1))
        self.assertEqual(content, "Content 1")
    
    def test_load_multiple_documents(self) -> None:
        """Test loading multiple documents."""
        loader = DocumentLoader()
        docs = loader.load_multiple([str(self.file1), str(self.file2)])
        self.assertEqual(len(docs), 2)
        self.assertIn(str(self.file1), docs)
        self.assertIn(str(self.file2), docs)


if __name__ == "__main__":
    unittest.main()
