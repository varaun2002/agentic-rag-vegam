import time
import logging
from functools import wraps
from typing import Callable, Any

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('/Users/varaungandhi/Desktop/Vegam/rag_system.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def retry_with_backoff(max_retries: int = 3, backoff_factor: float = 2.0):
    """Decorator for retry logic with exponential backoff."""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            last_exception = None
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    wait_time = backoff_factor ** attempt
                    logger.warning(
                        f"Attempt {attempt + 1}/{max_retries} failed for "
                        f"{func.__name__}: {str(e)}. Retrying in {wait_time}s..."
                    )
                    time.sleep(wait_time)
            logger.error(f"All {max_retries} attempts failed for {func.__name__}")
            raise last_exception
        return wrapper
    return decorator


def validate_query(query: str) -> tuple[bool, str]:
    """Validate user query input."""
    if not query or not query.strip():
        return False, "Query cannot be empty"
    if len(query.strip()) < 3:
        return False, "Query too short - please be more specific"
    if len(query) > 2000:
        return False, "Query too long - please keep under 2000 characters"
    return True, ""


def validate_file(file_path: str) -> tuple[bool, str]:
    """Validate file before processing."""
    import os
    from pathlib import Path

    if not os.path.exists(file_path):
        return False, f"File not found: {file_path}"

    size = os.path.getsize(file_path)
    if size == 0:
        return False, "File is empty"
    if size > 100 * 1024 * 1024:  # 100MB
        return False, "File too large - maximum 100MB"

    allowed_extensions = {'.pdf', '.docx', '.doc', '.pptx', '.ppt', '.xlsx', '.xls', '.txt'}
    ext = Path(file_path).suffix.lower()
    if ext not in allowed_extensions:
        return False, f"Unsupported file type: {ext}"

    return True, ""


class RAGException(Exception):
    """Base exception for RAG system errors."""
    pass

class DocumentLoadError(RAGException):
    """Raised when document loading fails."""
    pass

class VectorStoreError(RAGException):
    """Raised when vector store operations fail."""
    pass

class LLMError(RAGException):
    """Raised when LLM calls fail."""
    pass

class RetrievalError(RAGException):
    """Raised when retrieval fails."""
    pass