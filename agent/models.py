"""
Data models for the Agentic RAG Knowledge Graph system.
Defines Pydantic models for API requests/responses and internal data structures.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field, ConfigDict
from enum import Enum


class ProviderType(str, Enum):
    """Supported LLM providers."""
    OPENAI = "openai"
    ANTHROPIC = "anthropic" 
    GEMINI = "gemini"
    OLLAMA = "ollama"
    OPENROUTER = "openrouter"


class SearchType(str, Enum):
    """Types of search operations."""
    VECTOR = "vector"
    GRAPH = "graph"
    HYBRID = "hybrid"


class ToolUsage(BaseModel):
    """Represents usage of a tool by the agent."""
    tool_name: str
    parameters: Dict[str, Any] = Field(default_factory=dict)
    result_summary: Optional[str] = None
    execution_time: Optional[float] = None
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "tool_name": "vector_search",
                "parameters": {"query": "Microsoft AI initiatives", "limit": 10},
                "result_summary": "Found 8 relevant chunks about Microsoft's AI research",
                "execution_time": 0.245
            }
        }
    )


class ChatMessage(BaseModel):
    """A single message in a chat conversation."""
    role: str = Field(..., description="Message role: 'user' or 'assistant'")
    content: str = Field(..., description="Message content")
    timestamp: datetime = Field(default_factory=datetime.now)
    tools_used: List[ToolUsage] = Field(default_factory=list)
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "role": "user",
                "content": "What are Google's main AI initiatives?",
                "timestamp": "2024-01-15T10:30:00Z",
                "tools_used": []
            }
        }
    )


class ChatRequest(BaseModel):
    """Request model for chat endpoints."""
    message: str = Field(..., description="User's message", min_length=1, max_length=10000)
    session_id: Optional[str] = Field(None, description="Optional session ID for conversation context")
    max_tokens: Optional[int] = Field(2000, description="Maximum tokens in response", ge=100, le=8000)
    temperature: Optional[float] = Field(0.7, description="LLM temperature", ge=0.0, le=2.0)
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "message": "Compare Microsoft and Google's AI strategies",
                "session_id": "user_123_session",
                "max_tokens": 2000,
                "temperature": 0.7
            }
        }
    )


class ChatResponse(BaseModel):
    """Response model for chat endpoints."""
    response: str = Field(..., description="Agent's response")
    session_id: str = Field(..., description="Session ID for this conversation")
    tools_used: List[ToolUsage] = Field(default_factory=list, description="Tools used to generate response")
    total_tokens: Optional[int] = Field(None, description="Total tokens used")
    response_time: Optional[float] = Field(None, description="Response generation time in seconds")
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "response": "Microsoft and Google have different AI strategies...",
                "session_id": "user_123_session",
                "tools_used": [
                    {
                        "tool_name": "hybrid_search",
                        "parameters": {"query": "Microsoft Google AI strategy", "limit": 10},
                        "result_summary": "Found comparative analysis across 12 documents"
                    }
                ],
                "total_tokens": 1543,
                "response_time": 2.34
            }
        }
    )


class DocumentChunk(BaseModel):
    """Represents a document chunk with embedding."""
    id: int
    document_id: int
    content: str
    similarity: Optional[float] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "id": 123,
                "document_id": 45,
                "content": "Microsoft announced significant investments in AI research...",
                "similarity": 0.87,
                "metadata": {"source": "microsoft_ai_2024.md", "chunk_index": 5}
            }
        }
    )


class Entity(BaseModel):
    """Represents an entity in the knowledge graph."""
    id: int
    name: str
    entity_type: str
    description: Optional[str] = None
    properties: Dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "id": 67,
                "name": "Microsoft",
                "entity_type": "company",
                "description": "Technology corporation founded by Bill Gates and Paul Allen",
                "properties": {"founded": "1975", "headquarters": "Redmond, WA"},
                "confidence": 0.95
            }
        }
    )


class Relationship(BaseModel):
    """Represents a relationship between entities."""
    id: int
    source_entity: Entity
    target_entity: Entity
    relationship_type: str
    description: Optional[str] = None
    properties: Dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "id": 89,
                "source_entity": {"id": 67, "name": "Microsoft", "entity_type": "company"},
                "target_entity": {"id": 78, "name": "OpenAI", "entity_type": "company"},
                "relationship_type": "partnership",
                "description": "Strategic partnership for AI development",
                "properties": {"investment_amount": "10B", "year": "2019"},
                "confidence": 0.92
            }
        }
    )


class SearchResult(BaseModel):
    """Generic search result container."""
    search_type: SearchType
    query: str
    results: List[Union[DocumentChunk, Entity, Relationship]]
    total_results: int
    execution_time: float
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "search_type": "hybrid",
                "query": "Microsoft AI research",
                "results": [
                    {
                        "id": 123,
                        "document_id": 45,
                        "content": "Microsoft's AI research focuses on...",
                        "similarity": 0.89
                    }
                ],
                "total_results": 15,
                "execution_time": 0.156
            }
        }
    )


class HealthStatus(BaseModel):
    """Health check response model."""
    status: str = Field(..., description="Service status")
    timestamp: datetime = Field(default_factory=datetime.now)
    version: Optional[str] = Field(None, description="Application version")
    database_connected: bool = Field(..., description="Database connection status")
    neo4j_connected: bool = Field(..., description="Neo4j connection status")
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "status": "healthy",
                "timestamp": "2024-01-15T10:30:00Z",
                "version": "1.0.0",
                "database_connected": True,
                "neo4j_connected": True
            }
        }
    )


class ErrorResponse(BaseModel):
    """Error response model."""
    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")
    error_code: Optional[str] = Field(None, description="Application-specific error code")
    timestamp: datetime = Field(default_factory=datetime.now)
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "error": "Database connection failed",
                "detail": "Unable to connect to PostgreSQL server",
                "error_code": "DB_CONNECTION_ERROR",
                "timestamp": "2024-01-15T10:30:00Z"
            }
        }
    )


class IngestDocument(BaseModel):
    """Model for document ingestion requests."""
    filename: str = Field(..., description="Document filename")
    content: str = Field(..., description="Document content")
    title: Optional[str] = Field(None, description="Document title")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "filename": "microsoft_ai_2024.md",
                "content": "# Microsoft AI Initiatives 2024\n\nMicrosoft has announced...",
                "title": "Microsoft AI Initiatives 2024",
                "metadata": {"author": "Microsoft Corp", "category": "technology"}
            }
        }
    )


class IngestResponse(BaseModel):
    """Response model for document ingestion."""
    document_id: int = Field(..., description="Created document ID")
    chunks_created: int = Field(..., description="Number of chunks created")
    entities_extracted: int = Field(..., description="Number of entities extracted")
    relationships_created: int = Field(..., description="Number of relationships created")
    processing_time: float = Field(..., description="Total processing time in seconds")
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "document_id": 42,
                "chunks_created": 15,
                "entities_extracted": 23,
                "relationships_created": 18,
                "processing_time": 45.67
            }
        }
    )


# Configuration models
class DatabaseConfig(BaseModel):
    """Database configuration."""
    url: str
    pool_size: int = 10
    max_overflow: int = 20
    pool_timeout: int = 30


class Neo4jConfig(BaseModel):
    """Neo4j configuration."""
    uri: str
    username: str
    password: str
    database: Optional[str] = "neo4j"


class LLMConfig(BaseModel):
    """LLM provider configuration."""
    provider: ProviderType
    base_url: str
    api_key: str
    model: str
    max_tokens: int = 2000
    temperature: float = 0.7


class EmbeddingConfig(BaseModel):
    """Embedding provider configuration."""
    provider: ProviderType
    base_url: str
    api_key: str
    model: str
    dimensions: int = 1536


class AppConfig(BaseModel):
    """Application configuration."""
    database: DatabaseConfig
    neo4j: Neo4jConfig
    llm: LLMConfig
    embedding: EmbeddingConfig
    log_level: str = "INFO"
    port: int = 8058
    cors_origins: List[str] = ["*"]