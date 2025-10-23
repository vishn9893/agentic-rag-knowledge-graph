"""
Embedding generation module for the Agentic RAG Knowledge Graph system.
Handles text embeddings for vector search capabilities.
"""

import asyncio
import logging
import os
from typing import List, Optional, Dict, Any
import numpy as np

from agent.providers import ProviderFactory, load_embedding_config, ProviderError
from agent.models import LLMConfig, ProviderType


logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """Handles embedding generation for text chunks and entities."""
    
    def __init__(self, config: Optional[LLMConfig] = None):
        """
        Initialize the embedding generator.
        
        Args:
            config: LLM configuration for embedding provider
        """
        self.config = config or load_embedding_config()
        self.provider = None
        self._initialized = False
        
    async def initialize(self):
        """Initialize the embedding provider."""
        if self._initialized:
            return
            
        try:
            self.provider = ProviderFactory.create_provider(self.config)
            await self.provider.initialize()
            self._initialized = True
            logger.info(f"Embedding provider initialized: {self.config.provider}")
            
        except Exception as e:
            logger.error(f"Failed to initialize embedding provider: {e}")
            raise ProviderError(f"Embedding provider initialization failed: {e}")
    
    async def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text to embed
            
        Returns:
            List of float values representing the embedding
        """
        if not self._initialized:
            await self.initialize()
            
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")
            
        try:
            # Clean and prepare text
            cleaned_text = self._preprocess_text(text)
            
            # Generate embedding
            embedding = await self.provider.generate_embedding(cleaned_text)
            
            # Validate embedding
            if not embedding or len(embedding) == 0:
                raise ValueError("Empty embedding returned")
                
            return embedding
            
        except Exception as e:
            logger.error(f"Embedding generation failed for text: {text[:100]}... Error: {e}")
            raise ProviderError(f"Embedding generation failed: {e}")
    
    async def generate_embeddings_batch(
        self, 
        texts: List[str], 
        batch_size: int = 10
    ) -> List[List[float]]:
        """
        Generate embeddings for multiple texts in batches.
        
        Args:
            texts: List of texts to embed
            batch_size: Number of texts to process at once
            
        Returns:
            List of embeddings corresponding to input texts
        """
        if not texts:
            return []
            
        if not self._initialized:
            await self.initialize()
            
        embeddings = []
        
        # Process in batches to avoid overwhelming the API
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            
            # Generate embeddings for this batch
            batch_tasks = [
                self.generate_embedding(text) 
                for text in batch
            ]
            
            try:
                batch_embeddings = await asyncio.gather(*batch_tasks, return_exceptions=True)
                
                # Handle any errors in the batch
                for j, result in enumerate(batch_embeddings):
                    if isinstance(result, Exception):
                        logger.error(f"Failed to embed text {i+j}: {result}")
                        # Use zero vector as fallback
                        embeddings.append([0.0] * self._get_embedding_dimension())
                    else:
                        embeddings.append(result)
                        
            except Exception as e:
                logger.error(f"Batch embedding failed: {e}")
                # Add zero vectors for the entire batch
                for _ in batch:
                    embeddings.append([0.0] * self._get_embedding_dimension())
            
            # Small delay between batches to be respectful to API limits
            if i + batch_size < len(texts):
                await asyncio.sleep(0.1)
                
        return embeddings
    
    def _preprocess_text(self, text: str) -> str:
        """
        Preprocess text before embedding generation.
        
        Args:
            text: Raw text
            
        Returns:
            Cleaned text ready for embedding
        """
        # Basic text cleaning
        text = text.strip()
        
        # Remove excessive whitespace
        import re
        text = re.sub(r'\s+', ' ', text)
        
        # Truncate if too long (most embedding models have token limits)
        max_chars = 8000  # Conservative limit
        if len(text) > max_chars:
            text = text[:max_chars] + "..."
            logger.warning(f"Text truncated to {max_chars} characters")
            
        return text
    
    def _get_embedding_dimension(self) -> int:
        """
        Get the expected embedding dimension for the current model.
        
        Returns:
            Number of dimensions in the embedding vector
        """
        # Common embedding dimensions by model
        dimension_map = {
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072,
            "text-embedding-ada-002": 1536,
            "nomic-embed-text": 768,
            "models/embedding-001": 768,  # Gemini
        }
        
        return dimension_map.get(self.config.model, 1536)  # Default to OpenAI small
    
    async def compute_similarity(
        self, 
        embedding1: List[float], 
        embedding2: List[float]
    ) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            
        Returns:
            Cosine similarity score between -1 and 1
        """
        try:
            # Convert to numpy arrays
            vec1 = np.array(embedding1, dtype=np.float32)
            vec2 = np.array(embedding2, dtype=np.float32)
            
            # Compute cosine similarity
            dot_product = np.dot(vec1, vec2)
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
                
            similarity = dot_product / (norm1 * norm2)
            return float(similarity)
            
        except Exception as e:
            logger.error(f"Similarity computation failed: {e}")
            return 0.0
    
    def get_provider_info(self) -> Dict[str, Any]:
        """
        Get information about the current embedding provider.
        
        Returns:
            Dictionary with provider information
        """
        return {
            "provider": self.config.provider.value,
            "model": self.config.model,
            "base_url": self.config.base_url,
            "dimensions": self._get_embedding_dimension(),
            "initialized": self._initialized
        }


# Utility functions for embedding operations
async def embed_text(text: str, config: Optional[LLMConfig] = None) -> List[float]:
    """
    Convenience function to embed a single text.
    
    Args:
        text: Text to embed
        config: Optional embedding configuration
        
    Returns:
        Embedding vector
    """
    embedder = EmbeddingGenerator(config)
    return await embedder.generate_embedding(text)


async def embed_texts(texts: List[str], config: Optional[LLMConfig] = None) -> List[List[float]]:
    """
    Convenience function to embed multiple texts.
    
    Args:
        texts: List of texts to embed
        config: Optional embedding configuration
        
    Returns:
        List of embedding vectors
    """
    embedder = EmbeddingGenerator(config)
    return await embedder.generate_embeddings_batch(texts)


def validate_embedding(embedding: List[float], expected_dim: int = None) -> bool:
    """
    Validate that an embedding vector is properly formatted.
    
    Args:
        embedding: Embedding vector to validate
        expected_dim: Expected dimension (optional)
        
    Returns:
        True if valid, False otherwise
    """
    if not embedding or not isinstance(embedding, list):
        return False
        
    if not all(isinstance(x, (int, float)) for x in embedding):
        return False
        
    if expected_dim and len(embedding) != expected_dim:
        return False
        
    # Check for NaN or infinite values
    if any(not np.isfinite(x) for x in embedding):
        return False
        
    return True