"""
Embedding Extraction Module
Generates fixed-length semantic representations using MiniLM.
"""
import numpy as np
from sentence_transformers import SentenceTransformer
import logging
from typing import Union, List

logger = logging.getLogger("tiguard.embedding")


class EmbeddingExtractor:
    """
    Wrapper for sentence-transformers embedding model.
    Uses all-MiniLM-L6-v2 (384-dim) by default.
    """
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Initialize embedding model.
        
        Args:
            model_name: HuggingFace model identifier
        """
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        logger.info(f"Embedding model loaded (dim={self.embedding_dim})")
    
    def embed(
        self, 
        texts: Union[str, List[str]], 
        batch_size: int = 32,
        show_progress_bar: bool = False
    ) -> np.ndarray:
        """
        Generate embeddings for text(s).
        
        Args:
            texts: Single text string or list of texts
            batch_size: Batch size for encoding
            show_progress_bar: Whether to show progress (useful for large batches)
        
        Returns:
            NumPy array of shape (n_texts, embedding_dim)
        """
        if isinstance(texts, str):
            texts = [texts]
        
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True,
            normalize_embeddings=False  # Keep raw embeddings
        )
        
        return embeddings
    
    def get_embedding_dim(self) -> int:
        """Return embedding dimensionality."""
        return self.embedding_dim


# Note: The model is frozen (no fine-tuning). This is by design for:
# 1. Computational efficiency
# 2. Avoiding overfitting to specific attack patterns
# 3. Maintaining generalization to unseen attacks
