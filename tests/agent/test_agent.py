"""
Tests for the agent module components.
"""

import pytest
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
import json

from agent.models import ChatRequest, ChatResponse, ProviderType, LLMConfig
from agent.providers import ProviderFactory, OpenAIProvider, ProviderError
from agent.agent import AgenticRAG, AgentContext


class TestProviders:
    """Test LLM provider functionality."""
    
    def test_provider_factory_creation(self):
        """Test provider factory creates correct provider types."""
        config = LLMConfig(
            provider=ProviderType.OPENAI,
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            model="gpt-4o-mini"
        )
        
        provider = ProviderFactory.create_provider(config)
        assert isinstance(provider, OpenAIProvider)
        assert provider.config == config
    
    def test_provider_factory_unsupported_provider(self):
        """Test provider factory raises error for unsupported providers."""
        with pytest.raises(ProviderError):
            # Create config with invalid provider
            config = LLMConfig(
                provider="invalid_provider",  # This should cause validation error
                base_url="https://api.example.com",
                api_key="test-key", 
                model="test-model"
            )
            ProviderFactory.create_provider(config)
    
    @pytest.mark.asyncio
    async def test_openai_provider_initialization(self):
        """Test OpenAI provider initialization."""
        config = LLMConfig(
            provider=ProviderType.OPENAI,
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            model="gpt-4o-mini"
        )
        
        provider = OpenAIProvider(config)
        assert not provider._initialized
        
        # Mock the OpenAI client
        with patch('agent.providers.openai') as mock_openai:
            mock_client = AsyncMock()
            mock_openai.AsyncOpenAI.return_value = mock_client
            
            await provider.initialize()
            assert provider._initialized
            assert provider.client == mock_client


class TestAgentContext:
    """Test agent context functionality."""
    
    def test_agent_context_creation(self):
        """Test agent context creation."""
        mock_db_pool = MagicMock()
        mock_neo4j = MagicMock()
        
        context = AgentContext(mock_db_pool, mock_neo4j, "test-session")
        
        assert context.db_pool == mock_db_pool
        assert context.neo4j_driver == mock_neo4j
        assert context.session_id == "test-session"
        assert context.tools_used == []
    
    def test_tool_usage_recording(self):
        """Test recording tool usage."""
        mock_db_pool = MagicMock()
        mock_neo4j = MagicMock()
        
        context = AgentContext(mock_db_pool, mock_neo4j)
        
        context.record_tool_usage(
            "vector_search",
            {"query": "test", "limit": 10},
            "Found 5 results",
            0.123
        )
        
        assert len(context.tools_used) == 1
        tool = context.tools_used[0]
        assert tool.tool_name == "vector_search"
        assert tool.parameters == {"query": "test", "limit": 10}
        assert tool.result_summary == "Found 5 results"
        assert tool.execution_time == 0.123


class TestModels:
    """Test Pydantic models."""
    
    def test_chat_request_validation(self):
        """Test chat request model validation."""
        # Valid request
        request = ChatRequest(message="Hello, world!")
        assert request.message == "Hello, world!"
        assert request.session_id is None
        assert request.max_tokens == 2000
        assert request.temperature == 0.7
        
        # Request with all fields
        request = ChatRequest(
            message="Test message",
            session_id="test-session",
            max_tokens=1500,
            temperature=0.5
        )
        assert request.session_id == "test-session"
        assert request.max_tokens == 1500
        assert request.temperature == 0.5
    
    def test_chat_request_validation_errors(self):
        """Test chat request validation errors."""
        # Empty message should fail
        with pytest.raises(ValueError):
            ChatRequest(message="")
            
        # Message too long should fail  
        with pytest.raises(ValueError):
            ChatRequest(message="x" * 10001)
            
        # Invalid temperature should fail
        with pytest.raises(ValueError):
            ChatRequest(message="test", temperature=3.0)
    
    def test_chat_response_model(self):
        """Test chat response model."""
        response = ChatResponse(
            response="Test response",
            session_id="test-session",
            tools_used=[],
            response_time=1.23
        )
        
        assert response.response == "Test response"
        assert response.session_id == "test-session"
        assert response.tools_used == []
        assert response.response_time == 1.23


@pytest.mark.asyncio  
class TestAgenticRAG:
    """Test the main agent functionality."""
    
    async def test_agent_initialization(self):
        """Test agent initialization."""
        mock_db_pool = MagicMock()
        mock_neo4j = MagicMock()
        
        # Mock provider creation
        with patch('agent.agent.load_provider_config') as mock_config:
            mock_config.return_value = LLMConfig(
                provider=ProviderType.OPENAI,
                base_url="https://api.openai.com/v1",
                api_key="test-key",
                model="gpt-4o-mini"
            )
            
            with patch('agent.agent.ProviderFactory.create_provider') as mock_factory:
                mock_provider = AsyncMock()
                mock_factory.return_value = mock_provider
                
                agent = AgenticRAG(mock_db_pool, mock_neo4j)
                
                assert agent.db_pool == mock_db_pool
                assert agent.neo4j_driver == mock_neo4j
                assert agent.provider == mock_provider
    
    async def test_chat_method(self):
        """Test the chat method."""
        mock_db_pool = AsyncMock()
        mock_neo4j = MagicMock()
        
        # Mock the entire agent setup
        with patch('agent.agent.load_provider_config') as mock_config:
            mock_config.return_value = LLMConfig(
                provider=ProviderType.OPENAI,
                base_url="https://api.openai.com/v1", 
                api_key="test-key",
                model="gpt-4o-mini"
            )
            
            with patch('agent.agent.ProviderFactory.create_provider') as mock_factory:
                mock_provider = AsyncMock()
                mock_factory.return_value = mock_provider
                
                with patch('agent.agent.Agent') as mock_agent_class:
                    mock_agent_instance = AsyncMock()
                    mock_agent_class.return_value = mock_agent_instance
                    
                    # Mock agent run result
                    mock_result = MagicMock()
                    mock_result.data = "Test response from agent"
                    mock_agent_instance.run.return_value = mock_result
                    
                    agent = AgenticRAG(mock_db_pool, mock_neo4j)
                    
                    request = ChatRequest(message="Test question")
                    response = await agent.chat(request)
                    
                    assert isinstance(response, ChatResponse)
                    assert response.response == "Test response from agent"
                    assert response.session_id is not None


class TestIntegration:
    """Integration tests for the complete system."""
    
    @pytest.mark.asyncio
    async def test_database_schema_compatibility(self):
        """Test that our models are compatible with the database schema."""
        # This would require a test database setup
        # For now, we'll just test that the SQL can be parsed
        
        from pathlib import Path
        schema_path = Path(__file__).parent.parent / "sql" / "schema.sql"
        
        if schema_path.exists():
            schema_content = schema_path.read_text()
            
            # Basic checks that schema contains expected tables
            assert "CREATE TABLE documents" in schema_content
            assert "CREATE TABLE chunks" in schema_content
            assert "CREATE TABLE entities" in schema_content
            assert "CREATE TABLE relationships" in schema_content
            assert "vector" in schema_content.lower()  # pgvector usage
    
    def test_configuration_loading(self):
        """Test configuration loading from environment."""
        import os
        from agent.providers import load_provider_config
        
        # Set test environment variables
        test_env = {
            "LLM_PROVIDER": "openai",
            "LLM_BASE_URL": "https://api.openai.com/v1",
            "LLM_API_KEY": "test-key",
            "LLM_CHOICE": "gpt-4o-mini"
        }
        
        # Temporarily set environment variables
        original_env = {}
        for key, value in test_env.items():
            original_env[key] = os.environ.get(key)
            os.environ[key] = value
        
        try:
            config = load_provider_config()
            assert config.provider == ProviderType.OPENAI
            assert config.base_url == "https://api.openai.com/v1"
            assert config.api_key == "test-key"
            assert config.model == "gpt-4o-mini"
        finally:
            # Restore original environment
            for key, value in original_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


# Test fixtures for common setup
@pytest.fixture
def mock_db_pool():
    """Mock database pool."""
    return AsyncMock()


@pytest.fixture  
def mock_neo4j_driver():
    """Mock Neo4j driver."""
    return MagicMock()


@pytest.fixture
def sample_chat_request():
    """Sample chat request for testing."""
    return ChatRequest(
        message="What are Microsoft's AI initiatives?",
        session_id="test-session"
    )


@pytest.fixture
def sample_llm_config():
    """Sample LLM configuration for testing."""
    return LLMConfig(
        provider=ProviderType.OPENAI,
        base_url="https://api.openai.com/v1",
        api_key="test-key", 
        model="gpt-4o-mini"
    )