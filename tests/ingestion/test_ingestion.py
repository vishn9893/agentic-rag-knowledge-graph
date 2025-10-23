"""
Tests for the ingestion module components.
"""

import pytest
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from pathlib import Path
import tempfile
import os

from ingestion.chunker import SemanticChunker, DocumentChunk, chunk_text
from ingestion.embedder import EmbeddingGenerator, validate_embedding
from ingestion.ingest import IngestionPipeline
from agent.models import LLMConfig, ProviderType


class TestSemanticChunker:
    """Test semantic chunking functionality."""
    
    def test_chunker_initialization(self):
        """Test chunker initialization with default parameters."""
        chunker = SemanticChunker()
        
        assert chunker.chunk_size == 600
        assert chunker.overlap == 100
        assert chunker.min_chunk_size == 200
        assert chunker.max_chunk_size == 1200
        assert chunker.use_semantic == True
    
    def test_chunker_custom_parameters(self):
        """Test chunker with custom parameters."""
        chunker = SemanticChunker(
            chunk_size=800,
            overlap=150,
            min_chunk_size=300,
            max_chunk_size=1500,
            use_semantic=False
        )
        
        assert chunker.chunk_size == 800
        assert chunker.overlap == 150
        assert chunker.min_chunk_size == 300
        assert chunker.max_chunk_size == 1500
        assert chunker.use_semantic == False
    
    @pytest.mark.asyncio
    async def test_simple_chunking(self):
        """Test simple token-based chunking."""
        chunker = SemanticChunker(
            chunk_size=100,  # Small for testing
            overlap=20,
            use_semantic=False  # Force simple chunking
        )
        
        # Create test content
        content = "This is a test document. " * 50  # Repeat to make it long enough
        
        chunks = await chunker.chunk_document(content, "test.md")
        
        assert len(chunks) > 1  # Should create multiple chunks
        assert all(isinstance(chunk, DocumentChunk) for chunk in chunks)
        assert all(chunk.content for chunk in chunks)  # All chunks should have content
        assert all(chunk.chunk_index >= 0 for chunk in chunks)  # Valid indices
    
    def test_token_estimation(self):
        """Test token count estimation."""
        chunker = SemanticChunker()
        
        text = "This is a simple test with ten words exactly here."
        estimated_tokens = chunker._estimate_tokens(text)
        
        # Should be roughly 10 * 1.3 = 13 tokens
        assert 10 <= estimated_tokens <= 15
    
    def test_chunking_stats(self):
        """Test getting chunking statistics."""
        chunker = SemanticChunker(chunk_size=500, overlap=75)
        stats = chunker.get_chunking_stats()
        
        assert stats["chunk_size"] == 500
        assert stats["overlap"] == 75
        assert "use_semantic" in stats
        assert "provider_available" in stats


class TestEmbeddingGenerator:
    """Test embedding generation functionality."""
    
    def test_embedding_generator_initialization(self):
        """Test embedding generator initialization."""
        config = LLMConfig(
            provider=ProviderType.OPENAI,
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            model="text-embedding-3-small"
        )
        
        embedder = EmbeddingGenerator(config)
        assert embedder.config == config
        assert not embedder._initialized
    
    @pytest.mark.asyncio
    async def test_embedding_generation_mock(self):
        """Test embedding generation with mocked provider."""
        config = LLMConfig(
            provider=ProviderType.OPENAI,
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            model="text-embedding-3-small"
        )
        
        embedder = EmbeddingGenerator(config)
        
        # Mock the provider
        mock_provider = AsyncMock()
        mock_provider.generate_embedding.return_value = [0.1] * 1536  # Mock 1536-dim embedding
        embedder.provider = mock_provider
        embedder._initialized = True
        
        embedding = await embedder.generate_embedding("test text")
        
        assert len(embedding) == 1536
        assert all(isinstance(x, float) for x in embedding)
        mock_provider.generate_embedding.assert_called_once_with("test text")
    
    @pytest.mark.asyncio  
    async def test_batch_embedding_generation(self):
        """Test batch embedding generation."""
        config = LLMConfig(
            provider=ProviderType.OPENAI,
            base_url="https://api.openai.com/v1", 
            api_key="test-key",
            model="text-embedding-3-small"
        )
        
        embedder = EmbeddingGenerator(config)
        
        # Mock the provider
        mock_provider = AsyncMock()
        mock_provider.generate_embedding.return_value = [0.1] * 1536
        embedder.provider = mock_provider
        embedder._initialized = True
        
        texts = ["text 1", "text 2", "text 3"]
        embeddings = await embedder.generate_embeddings_batch(texts, batch_size=2)
        
        assert len(embeddings) == 3
        assert all(len(emb) == 1536 for emb in embeddings)
        assert mock_provider.generate_embedding.call_count == 3
    
    def test_text_preprocessing(self):
        """Test text preprocessing functionality."""
        embedder = EmbeddingGenerator()
        
        # Test whitespace cleanup
        text = "  This   has    extra   spaces  "
        cleaned = embedder._preprocess_text(text)
        assert cleaned == "This has extra spaces"
        
        # Test long text truncation
        long_text = "word " * 2000  # Very long text
        cleaned = embedder._preprocess_text(long_text)
        assert len(cleaned) <= 8003  # 8000 + "..."
    
    def test_embedding_dimension_mapping(self):
        """Test embedding dimension mapping for different models."""
        # Test OpenAI models
        config = LLMConfig(
            provider=ProviderType.OPENAI,
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            model="text-embedding-3-small"
        )
        embedder = EmbeddingGenerator(config)
        assert embedder._get_embedding_dimension() == 1536
        
        # Test Ollama model
        config.model = "nomic-embed-text"
        embedder = EmbeddingGenerator(config)
        assert embedder._get_embedding_dimension() == 768
    
    async def test_similarity_computation(self):
        """Test cosine similarity computation."""
        embedder = EmbeddingGenerator()
        
        # Test identical vectors
        vec1 = [1.0, 0.0, 0.0]
        vec2 = [1.0, 0.0, 0.0]
        similarity = await embedder.compute_similarity(vec1, vec2)
        assert abs(similarity - 1.0) < 1e-6
        
        # Test orthogonal vectors
        vec1 = [1.0, 0.0]
        vec2 = [0.0, 1.0]
        similarity = await embedder.compute_similarity(vec1, vec2)
        assert abs(similarity - 0.0) < 1e-6
        
        # Test opposite vectors
        vec1 = [1.0, 0.0]
        vec2 = [-1.0, 0.0]
        similarity = await embedder.compute_similarity(vec1, vec2)
        assert abs(similarity - (-1.0)) < 1e-6


class TestIngestionPipeline:
    """Test document ingestion pipeline."""
    
    def test_pipeline_initialization(self):
        """Test pipeline initialization."""
        mock_db_pool = AsyncMock()
        mock_neo4j = MagicMock()
        
        with patch('ingestion.ingest.load_provider_config') as mock_config:
            mock_config.return_value = LLMConfig(
                provider=ProviderType.OPENAI,
                base_url="https://api.openai.com/v1",
                api_key="test-key",
                model="gpt-4o-mini"
            )
            
            pipeline = IngestionPipeline(
                db_pool=mock_db_pool,
                neo4j_driver=mock_neo4j,
                chunk_size=500,
                overlap=75,
                use_semantic_chunking=True,
                extract_entities=True
            )
            
            assert pipeline.db_pool == mock_db_pool
            assert pipeline.neo4j_driver == mock_neo4j
            assert pipeline.chunker.chunk_size == 500
            assert pipeline.chunker.overlap == 75
            assert pipeline.extract_entities == True
    
    def test_document_reading(self):
        """Test document reading functionality."""
        mock_db_pool = AsyncMock()
        mock_neo4j = MagicMock()
        
        with patch('ingestion.ingest.load_provider_config'):
            pipeline = IngestionPipeline(mock_db_pool, mock_neo4j)
            
            # Create a temporary file
            with tempfile.NamedTemporaryFile(mode='w', suffix='.md', delete=False) as f:
                f.write("# Test Document\n\nThis is a test document content.")
                temp_path = Path(f.name)
            
            try:
                content = pipeline._read_document(temp_path)
                assert content == "# Test Document\n\nThis is a test document content."
            finally:
                os.unlink(temp_path)
    
    def test_document_reading_invalid_file(self):
        """Test document reading with invalid file."""
        mock_db_pool = AsyncMock()
        mock_neo4j = MagicMock()
        
        with patch('ingestion.ingest.load_provider_config'):
            pipeline = IngestionPipeline(mock_db_pool, mock_neo4j)
            
            invalid_path = Path("nonexistent_file.md")
            
            with pytest.raises(Exception):  # Should raise some exception
                pipeline._read_document(invalid_path)


class TestUtilityFunctions:
    """Test utility functions."""
    
    @pytest.mark.asyncio
    async def test_chunk_text_utility(self):
        """Test the chunk_text utility function."""
        content = "This is a test document. " * 20  # Make it long enough to chunk
        
        with patch('ingestion.chunker.load_provider_config'):
            chunks = await chunk_text(
                content,
                chunk_size=100,
                overlap=20,
                use_semantic=False,  # Use simple chunking for predictable results
                filename="test.md"
            )
            
            assert len(chunks) > 0
            assert all(isinstance(chunk, DocumentChunk) for chunk in chunks)
            assert all(chunk.metadata.get("filename") == "test.md" for chunk in chunks)
    
    def test_validate_embedding_function(self):
        """Test embedding validation function."""
        # Valid embedding
        valid_embedding = [0.1, -0.5, 0.8, 0.0]
        assert validate_embedding(valid_embedding) == True
        
        # Invalid: not a list
        assert validate_embedding("not a list") == False
        
        # Invalid: empty list
        assert validate_embedding([]) == False
        
        # Invalid: contains non-numbers
        assert validate_embedding([0.1, "invalid", 0.3]) == False
        
        # Invalid: wrong dimension
        assert validate_embedding([0.1, 0.2], expected_dim=5) == False
        
        # Valid: correct dimension
        assert validate_embedding([0.1, 0.2], expected_dim=2) == True
        
        # Invalid: contains NaN
        import math
        assert validate_embedding([0.1, math.nan, 0.3]) == False
        
        # Invalid: contains infinity
        assert validate_embedding([0.1, math.inf, 0.3]) == False


# Test fixtures
@pytest.fixture
def sample_document_content():
    """Sample document content for testing."""
    return """# Sample Document

## Introduction
This is a sample document for testing purposes. It contains multiple paragraphs and sections to test the chunking functionality.

## Main Content  
The main content section includes information about various topics. This section is designed to be long enough to require chunking into multiple pieces.

### Subsection
This subsection provides additional details and examples to ensure the document has sufficient content for meaningful chunking tests.

## Conclusion
The conclusion wraps up the document and provides final thoughts on the testing approach.
"""


@pytest.fixture
def sample_embedding():
    """Sample embedding vector for testing."""
    return [0.1 * i for i in range(1536)]  # 1536-dimensional vector


@pytest.fixture
def mock_llm_config():
    """Mock LLM configuration for testing."""
    return LLMConfig(
        provider=ProviderType.OPENAI,
        base_url="https://api.openai.com/v1",
        api_key="test-key",
        model="gpt-4o-mini"
    )