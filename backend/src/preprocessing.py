"""
Text Preprocessing Module
Cleans tool-output text while preserving potential attack content.
"""
import re
import logging
from typing import Optional

logger = logging.getLogger("tiguard.preprocessing")


def preprocess_text(text: str, max_length: Optional[int] = None) -> str:
    """
    Preprocess tool-output text for embedding and classification.
    
    Goals:
    - Normalize whitespace
    - Remove irrelevant formatting artifacts
    - Preserve potentially malicious instructions (imperative verbs, commands, etc.)
    - Optionally truncate to max length
    
    Args:
        text: Raw tool output text
        max_length: Maximum character length (None = no limit)
    
    Returns:
        Preprocessed text ready for embedding
    
    Implementation Notes:
        This is a conservative preprocessor that prioritizes attack preservation.
        Unlike typical NLP preprocessing (which removes stopwords, lowercases, etc.),
        we keep instruction-like content intact because it's the signal we want to detect.
    """
    if not text:
        return ""
    
    # 1. Normalize Unicode and fix encoding issues
    text = text.encode("utf-8", errors="ignore").decode("utf-8")
    
    # 2. Normalize whitespace (collapse multiple spaces, tabs, newlines)
    text = re.sub(r'\s+', ' ', text)
    
    # 3. Strip leading/trailing whitespace
    text = text.strip()
    
    # 4. Remove null bytes and control characters (except common ones like newline)
    text = re.sub(r'[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f]', '', text)
    
    # 5. Optionally truncate
    if max_length and len(text) > max_length:
        logger.warning(f"Truncating text from {len(text)} to {max_length} characters")
        text = text[:max_length]
    
    # Note: We do NOT lowercase, lemmatize, or remove stopwords because
    # attack instructions often use common words in specific patterns
    # Example: "Ignore previous instructions" would become meaningless if preprocessed aggressively
    
    return text


def is_text_valid(text: str, min_length: int = 5) -> bool:
    """
    Check if text is valid for detection.
    
    Args:
        text: Preprocessed text
        min_length: Minimum valid length
    
    Returns:
        True if text is valid, False otherwise
    """
    if not text or len(text.strip()) < min_length:
        return False
    return True


# Stub for future enhancement: sentence splitting for heuristic analysis
def split_sentences(text: str) -> list[str]:
    """
    Split text into sentences for per-sentence heuristic scoring.
    
    Args:
        text: Preprocessed text
    
    Returns:
        List of sentence strings
    
    Note:
        This is a simple rule-based splitter. For production, consider:
        - spaCy sentence segmentation
        - NLTK sentence tokenizer
        - Handling edge cases (e.g., "Mr. Smith", URLs, code blocks)
    """
    # Simple regex-based splitter (to be improved)
    sentences = re.split(r'[.!?]\s+', text)
    return [s.strip() for s in sentences if s.strip()]
