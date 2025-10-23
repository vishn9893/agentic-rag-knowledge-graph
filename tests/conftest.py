"""
Test configuration and utilities.
"""

import pytest
import asyncio
import os
from unittest.mock import AsyncMock, MagicMock


# Configure pytest for async tests
@pytest.fixture(scope="session")
def event_loop():
    """Create an instance of the default event loop for the test session."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


# Common test fixtures
@pytest.fixture
def mock_db_connection():
    """Mock database connection for testing."""
    conn = AsyncMock()
    
    # Mock common database operations
    conn.execute.return_value = None
    conn.fetchrow.return_value = {"id": 1, "name": "test"}
    conn.fetchval.return_value = 1
    conn.fetch.return_value = [{"id": 1, "content": "test content"}]
    
    return conn


@pytest.fixture
def mock_db_pool():
    """Mock database connection pool."""
    pool = AsyncMock()
    
    # Mock pool.acquire() context manager
    mock_conn = AsyncMock()
    mock_conn.execute.return_value = None
    mock_conn.fetchrow.return_value = {"id": 1, "name": "test"}
    mock_conn.fetchval.return_value = 1
    mock_conn.fetch.return_value = [{"id": 1, "content": "test content"}]
    
    pool.acquire.return_value.__aenter__.return_value = mock_conn
    pool.acquire.return_value.__aexit__.return_value = None
    
    return pool


@pytest.fixture
def mock_neo4j_driver():
    """Mock Neo4j driver for testing."""
    driver = MagicMock()
    
    # Mock driver methods
    driver.verify_connectivity.return_value = None
    driver.close.return_value = None
    
    return driver


@pytest.fixture
def sample_document_metadata():
    """Sample document metadata for testing."""
    return {
        "author": "Test Author",
        "created_date": "2024-01-01",
        "category": "technology",
        "tags": ["ai", "machine-learning", "nlp"]
    }


@pytest.fixture
def sample_entities():
    """Sample entities for knowledge graph testing."""
    return [
        {
            "name": "Microsoft",
            "type": "company",
            "description": "Technology corporation",
            "confidence": 0.95
        },
        {
            "name": "OpenAI",
            "type": "company", 
            "description": "AI research company",
            "confidence": 0.90
        },
        {
            "name": "GPT-4",
            "type": "technology",
            "description": "Large language model",
            "confidence": 0.85
        }
    ]


@pytest.fixture
def sample_relationships():
    """Sample relationships for knowledge graph testing."""
    return [
        {
            "source": "Microsoft",
            "target": "OpenAI",
            "type": "partnership",
            "description": "Strategic AI partnership",
            "confidence": 0.92
        },
        {
            "source": "OpenAI",
            "target": "GPT-4", 
            "type": "develops",
            "description": "OpenAI developed GPT-4",
            "confidence": 0.98
        }
    ]


# Test environment setup
def pytest_configure(config):
    """Configure pytest with custom markers and settings."""
    # Add custom markers
    config.addinivalue_line(
        "markers", "integration: mark test as integration test"
    )
    config.addinivalue_line(
        "markers", "slow: mark test as slow running"
    )
    config.addinivalue_line(
        "markers", "requires_db: mark test as requiring database connection"
    )
    config.addinivalue_line(
        "markers", "requires_llm: mark test as requiring LLM API access"
    )


def pytest_runtest_setup(item):
    """Setup for each test run."""
    # Set test environment variables
    os.environ.setdefault("APP_ENV", "testing")
    os.environ.setdefault("LOG_LEVEL", "DEBUG")
    
    # Mock API keys for testing (don't use real ones in tests)
    os.environ.setdefault("LLM_API_KEY", "test-key")
    os.environ.setdefault("EMBEDDING_API_KEY", "test-key")
    os.environ.setdefault("NEO4J_PASSWORD", "test-password")


@pytest.fixture(autouse=True)
def setup_test_environment(monkeypatch):
    """Automatically setup test environment for all tests."""
    # Set test configuration
    monkeypatch.setenv("APP_ENV", "testing")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    
    # Mock sensitive environment variables
    monkeypatch.setenv("DATABASE_URL", "postgresql://test:test@localhost:5432/test")
    monkeypatch.setenv("NEO4J_URI", "bolt://localhost:7687")
    monkeypatch.setenv("NEO4J_USER", "neo4j")
    monkeypatch.setenv("NEO4J_PASSWORD", "test-password")
    
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_CHOICE", "gpt-4o-mini")
    
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("EMBEDDING_API_KEY", "test-key")
    monkeypatch.setenv("EMBEDDING_MODEL", "text-embedding-3-small")


# Helper functions for tests
def create_mock_embedding(dimensions: int = 1536) -> list[float]:
    """Create a mock embedding vector of specified dimensions."""
    return [0.1 * (i % 10) for i in range(dimensions)]


def create_mock_document_chunk(content: str, chunk_index: int = 0) -> dict:
    """Create a mock document chunk for testing."""
    return {
        "id": chunk_index + 1,
        "document_id": 1,
        "chunk_index": chunk_index,
        "content": content,
        "token_count": len(content.split()),
        "metadata": {"source": "test.md"}
    }


async def async_mock_return(value):
    """Helper to create async mock that returns a value."""
    return value


# Custom assertions
def assert_valid_embedding(embedding: list, expected_dim: int = 1536):
    """Assert that an embedding is valid."""
    assert isinstance(embedding, list), "Embedding should be a list"
    assert len(embedding) == expected_dim, f"Embedding should have {expected_dim} dimensions"
    assert all(isinstance(x, (int, float)) for x in embedding), "All embedding values should be numbers"


def assert_valid_chunk(chunk, expected_fields: list = None):
    """Assert that a document chunk is valid."""
    expected_fields = expected_fields or ["content", "chunk_index", "token_count"]
    
    for field in expected_fields:
        assert hasattr(chunk, field), f"Chunk should have {field} field"
    
    assert len(chunk.content) > 0, "Chunk content should not be empty"
    assert chunk.chunk_index >= 0, "Chunk index should be non-negative"
    assert chunk.token_count > 0, "Token count should be positive"