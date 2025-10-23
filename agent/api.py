"""
FastAPI application for the Agentic RAG Knowledge Graph system.
Provides REST API endpoints with streaming support for the AI agent.
"""

import asyncio
import logging
import os
import json
from contextlib import asynccontextmanager
from typing import Dict, Any

import asyncpg
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from neo4j import AsyncGraphDatabase
import uvicorn
from pydantic import ValidationError

from agent.agent import AgenticRAG
from agent.models import (
    ChatRequest, ChatResponse, HealthStatus, ErrorResponse,
    IngestDocument, IngestResponse
)


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class AppState:
    """Application state management."""
    
    def __init__(self):
        self.db_pool: asyncpg.Pool = None
        self.neo4j_driver = None
        self.agent: AgenticRAG = None
        
    async def initialize(self):
        """Initialize database connections and agent."""
        try:
            # Initialize PostgreSQL connection pool
            database_url = os.getenv("DATABASE_URL")
            if not database_url:
                raise ValueError("DATABASE_URL environment variable is required")
                
            self.db_pool = await asyncpg.create_pool(
                database_url,
                min_size=5,
                max_size=20,
                command_timeout=60
            )
            
            # Test database connection
            async with self.db_pool.acquire() as conn:
                await conn.execute("SELECT 1")
            logger.info("PostgreSQL connection established")
            
            # Initialize Neo4j connection
            neo4j_uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
            neo4j_user = os.getenv("NEO4J_USER", "neo4j")
            neo4j_password = os.getenv("NEO4J_PASSWORD")
            
            if not neo4j_password:
                raise ValueError("NEO4J_PASSWORD environment variable is required")
                
            self.neo4j_driver = AsyncGraphDatabase.driver(
                neo4j_uri,
                auth=(neo4j_user, neo4j_password)
            )
            
            # Test Neo4j connection
            await self.neo4j_driver.verify_connectivity()
            logger.info("Neo4j connection established")
            
            # Initialize agent
            self.agent = AgenticRAG(self.db_pool, self.neo4j_driver)
            logger.info("Agent initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize application: {e}")
            raise
            
    async def cleanup(self):
        """Clean up resources."""
        if self.db_pool:
            await self.db_pool.close()
            logger.info("PostgreSQL pool closed")
            
        if self.neo4j_driver:
            await self.neo4j_driver.close()
            logger.info("Neo4j driver closed")


# Global app state
app_state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan management."""
    # Startup
    await app_state.initialize()
    yield
    # Shutdown  
    await app_state.cleanup()


# Create FastAPI app
app = FastAPI(
    title="Agentic RAG Knowledge Graph API",
    description="AI agent system combining RAG with knowledge graphs for technology company insights",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Dependency to get agent
def get_agent() -> AgenticRAG:
    """Dependency to get the agent instance."""
    if not app_state.agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    return app_state.agent


# Health check endpoint
@app.get("/health", response_model=HealthStatus)
async def health_check():
    """Check the health of the application and its dependencies."""
    try:
        # Check database connectivity
        db_connected = False
        if app_state.db_pool:
            try:
                async with app_state.db_pool.acquire() as conn:
                    await conn.execute("SELECT 1")
                db_connected = True
            except Exception as e:
                logger.error(f"Database health check failed: {e}")
        
        # Check Neo4j connectivity  
        neo4j_connected = False
        if app_state.neo4j_driver:
            try:
                await app_state.neo4j_driver.verify_connectivity()
                neo4j_connected = True
            except Exception as e:
                logger.error(f"Neo4j health check failed: {e}")
                
        status = "healthy" if (db_connected and neo4j_connected) else "degraded"
        
        return HealthStatus(
            status=status,
            database_connected=db_connected,
            neo4j_connected=neo4j_connected,
            version="1.0.0"
        )
        
    except Exception as e:
        logger.error(f"Health check error: {e}")
        return HealthStatus(
            status="unhealthy",
            database_connected=False,
            neo4j_connected=False
        )


# Chat endpoint (non-streaming)
@app.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    agent: AgenticRAG = Depends(get_agent)
):
    """
    Chat with the AI agent using the hybrid RAG + Knowledge Graph system.
    
    The agent can use multiple search strategies:
    - Vector search for semantic similarity
    - Graph search for entity relationships  
    - Hybrid search for comprehensive analysis
    """
    try:
        response = await agent.chat(request)
        return response
        
    except ValidationError as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(status_code=400, detail=str(e))
        
    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Streaming chat endpoint
@app.post("/chat/stream")
async def chat_stream(
    request: ChatRequest,
    agent: AgenticRAG = Depends(get_agent)
):
    """
    Stream chat responses from the AI agent in real-time.
    
    Returns Server-Sent Events (SSE) format for real-time streaming.
    """
    try:
        return StreamingResponse(
            agent.chat_stream(request),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Headers": "*",
            }
        )
        
    except ValidationError as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(status_code=400, detail=str(e))
        
    except Exception as e:
        logger.error(f"Streaming error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Document ingestion endpoint
@app.post("/ingest", response_model=IngestResponse)
async def ingest_document(
    document: IngestDocument,
    agent: AgenticRAG = Depends(get_agent)
):
    """
    Ingest a new document into the system.
    
    This endpoint processes the document through the ingestion pipeline,
    creating chunks, embeddings, and knowledge graph entities/relationships.
    """
    try:
        # This would typically call the ingestion pipeline
        # For now, return a placeholder response
        return IngestResponse(
            document_id=1,
            chunks_created=0,
            entities_extracted=0, 
            relationships_created=0,
            processing_time=0.0
        )
        
    except ValidationError as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(status_code=400, detail=str(e))
        
    except Exception as e:
        logger.error(f"Ingestion error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Search endpoints for direct access to search tools
@app.post("/search/vector")
async def vector_search(
    query: str,
    limit: int = 10,
    agent: AgenticRAG = Depends(get_agent)
):
    """Direct vector search endpoint for finding semantically similar content."""
    try:
        # This would call the vector search tool directly
        # Implementation would be similar to the agent tool
        return {"message": "Vector search not implemented in direct endpoint yet"}
        
    except Exception as e:
        logger.error(f"Vector search error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/search/graph")  
async def graph_search(
    query: str,
    limit: int = 10,
    agent: AgenticRAG = Depends(get_agent)
):
    """Direct graph search endpoint for finding entities and relationships."""
    try:
        # This would call the graph search tool directly
        return {"message": "Graph search not implemented in direct endpoint yet"}
        
    except Exception as e:
        logger.error(f"Graph search error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Statistics and monitoring endpoints
@app.get("/stats")
async def get_stats():
    """Get system statistics and metrics."""
    try:
        stats = {}
        
        if app_state.db_pool:
            async with app_state.db_pool.acquire() as conn:
                # Document statistics
                doc_stats = await conn.fetchrow("""
                    SELECT COUNT(*) as document_count,
                           SUM(CASE WHEN chunks.id IS NOT NULL THEN 1 ELSE 0 END) as chunk_count
                    FROM documents 
                    LEFT JOIN chunks ON documents.id = chunks.document_id
                """)
                
                # Entity statistics
                entity_stats = await conn.fetchrow("""
                    SELECT COUNT(*) as entity_count,
                           COUNT(DISTINCT entity_type) as entity_types
                    FROM entities
                """)
                
                # Relationship statistics
                rel_stats = await conn.fetchrow("""
                    SELECT COUNT(*) as relationship_count,
                           COUNT(DISTINCT relationship_type) as relationship_types
                    FROM relationships
                """)
                
                stats.update({
                    "documents": dict(doc_stats) if doc_stats else {},
                    "entities": dict(entity_stats) if entity_stats else {},
                    "relationships": dict(rel_stats) if rel_stats else {}
                })
        
        return stats
        
    except Exception as e:
        logger.error(f"Stats error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Error handlers
@app.exception_handler(ValidationError)
async def validation_exception_handler(request, exc):
    return HTTPException(status_code=400, detail=str(exc))


@app.exception_handler(500)
async def internal_server_error_handler(request, exc):
    logger.error(f"Internal server error: {exc}")
    return HTTPException(status_code=500, detail="Internal server error")


# Main entry point
def main():
    """Run the FastAPI application."""
    port = int(os.getenv("APP_PORT", "8058"))
    
    uvicorn.run(
        "agent.api:app",
        host="0.0.0.0",
        port=port,
        reload=True if os.getenv("APP_ENV") == "development" else False,
        log_level=os.getenv("LOG_LEVEL", "info").lower()
    )


if __name__ == "__main__":
    main()