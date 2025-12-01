"""
Logging utility module for the RAG pipeline.
Implements structured logging with file and console output.
"""

import logging
import logging.handlers
from pathlib import Path
from typing import Optional

from config.settings import get_settings


class LoggerFactory:
    """
    Factory pattern implementation for creating configured loggers.
    Ensures consistent logging across the application.
    """
    
    _loggers: dict[str, logging.Logger] = {}
    
    @classmethod
    def get_logger(cls, name: str) -> logging.Logger:
        """
        Get or create a logger with the given name.
        
        Args:
            name: Logger name (typically __name__)
            
        Returns:
            logging.Logger: Configured logger instance
        """
        if name in cls._loggers:
            return cls._loggers[name]
        
        logger = logging.getLogger(name)
        
        # Only configure if not already configured
        if not logger.handlers:
            cls._configure_logger(logger)
            cls._loggers[name] = logger
        
        return logger
    
    @classmethod
    def _configure_logger(cls, logger: logging.Logger) -> None:
        """
        Configure a logger with file and console handlers.
        
        Args:
            logger: Logger to configure
        """
        settings = get_settings()
        logger.setLevel(logging.DEBUG if settings.debug_mode else logging.INFO)
        
        # Create formatters
        detailed_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        simple_formatter = logging.Formatter(
            '%(levelname)s - %(message)s'
        )
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(simple_formatter)
        logger.addHandler(console_handler)
        
        # File handler
        log_file = settings.logs_dir / f"{logger.name}.log"
        file_handler = logging.handlers.RotatingFileHandler(
            log_file,
            maxBytes=10_000_000,  # 10MB
            backupCount=5
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(detailed_formatter)
        logger.addHandler(file_handler)


def get_logger(name: str) -> logging.Logger:
    """
    Convenience function to get a logger.
    
    Args:
        name: Logger name (typically __name__)
        
    Returns:
        logging.Logger: Configured logger instance
    """
    return LoggerFactory.get_logger(name)
