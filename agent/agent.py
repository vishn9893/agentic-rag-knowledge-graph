"""
Main Pydantic AI agent for the Agentic RAG Knowledge Graph system.
Handles tool selection and orchestration for hybrid search capabilities.
"""

import asyncio
import json
import logging
import time
from typing import Any, Dict, List, Optional, Union, AsyncGenerator
from datetime import datetime
import uuid

import asyncpg
from neo4j import AsyncGraphDatabase
from pydantic_ai import Agent, RunContext
from pydantic_ai.models import Model, ModelRequest, ModelResponse

from agent.models import (
    ChatRequest, ChatResponse, ChatMessage, ToolUsage, 
    SearchResult, DocumentChunk, Entity, Relationship, SearchType
)
from agent.providers import ProviderFactory, load_provider_config, ProviderError
from agent.prompts import (
    SYSTEM_PROMPT, VECTOR_SEARCH_PROMPT, GRAPH_SEARCH_PROMPT, 
    HYBRID_SEARCH_PROMPT, ERROR_RECOVERY_PROMPT, NO_RESULTS_PROMPT
)


logger = logging.getLogger(__name__)


class AgentContext:
    """Context object passed to agent tools."""
    
    def __init__(self, db_pool: asyncpg.Pool, neo4j_driver, session_id: str = None):
        self.db_pool = db_pool
        self.neo4j_driver = neo4j_driver
        self.session_id = session_id or str(uuid.uuid4())
        self.tools_used: List[ToolUsage] = []
        
    def record_tool_usage(self, tool_name: str, parameters: Dict[str, Any], 
                         result_summary: str = None, execution_time: float = None):
        """Record usage of a tool for tracking and response generation."""
        self.tools_used.append(ToolUsage(
            tool_name=tool_name,
            parameters=parameters,
            result_summary=result_summary,
            execution_time=execution_time
        ))


class AgenticRAG:
    """Main agent class that orchestrates RAG + Knowledge Graph queries."""
    
    def __init__(self, db_pool: asyncpg.Pool, neo4j_driver):
        self.db_pool = db_pool
        self.neo4j_driver = neo4j_driver
        
        # Initialize provider
        try:
            provider_config = load_provider_config()
            self.provider = ProviderFactory.create_provider(provider_config)
        except Exception as e:
            logger.error(f"Failed to initialize LLM provider: {e}")
            raise
            
        # Initialize Pydantic AI agent
        self.agent = Agent(
            model=self._create_model_adapter(),
            system_prompt=SYSTEM_PROMPT,
            deps_type=AgentContext
        )
        
        # Register tools
        self._register_tools()
        
    def _create_model_adapter(self):
        """Create a model adapter for Pydantic AI."""
        # This is a simplified adapter - in practice you might need a more sophisticated wrapper
        class ProviderModelAdapter:
            def __init__(self, provider):
                self.provider = provider
                
            async def request(self, messages, **kwargs):
                # Convert Pydantic AI format to our provider format
                formatted_messages = [
                    {"role": msg.role, "content": msg.content} 
                    for msg in messages
                ]
                
                response = await self.provider.generate(
                    formatted_messages, 
                    stream=kwargs.get('stream', False),
                    **kwargs
                )
                
                return ModelResponse(content=response)
                
        return ProviderModelAdapter(self.provider)
        
    def _register_tools(self):
        """Register available tools with the agent."""
        
        @self.agent.tool
        async def vector_search(ctx: RunContext[AgentContext], query: str, limit: int = 10) -> str:
            """
            Perform semantic vector search across document chunks.
            Use this for finding information about specific topics, concepts, or general questions.
            
            Args:
                query: Search query for semantic similarity
                limit: Maximum number of results to return
            """
            start_time = time.time()
            
            try:
                # Generate embedding for query
                await self.provider.initialize()
                query_embedding = await self.provider.generate_embedding(query)
                
                # Search database
                async with ctx.deps.db_pool.acquire() as conn:
                    results = await conn.fetch("""
                        SELECT c.id, c.document_id, c.content, 
                               1 - (c.embedding <=> $1::vector) AS similarity,
                               c.metadata, d.filename
                        FROM chunks c
                        JOIN documents d ON c.document_id = d.id
                        WHERE c.embedding IS NOT NULL
                        ORDER BY c.embedding <=> $1::vector
                        LIMIT $2
                    """, query_embedding, limit)
                    
                execution_time = time.time() - start_time
                
                if not results:
                    ctx.deps.record_tool_usage(
                        "vector_search", 
                        {"query": query, "limit": limit},
                        "No results found",
                        execution_time
                    )
                    return NO_RESULTS_PROMPT.format(query=query)
                    
                # Format results
                formatted_results = []
                for row in results:
                    formatted_results.append({
                        "content": row['content'],
                        "similarity": float(row['similarity']),
                        "source": row['filename'],
                        "metadata": row['metadata']
                    })
                    
                result_summary = f"Found {len(formatted_results)} relevant chunks"
                ctx.deps.record_tool_usage(
                    "vector_search",
                    {"query": query, "limit": limit},
                    result_summary,
                    execution_time
                )
                
                return json.dumps({
                    "search_type": "vector",
                    "query": query,
                    "results": formatted_results,
                    "total_results": len(formatted_results)
                })
                
            except Exception as e:
                logger.error(f"Vector search error: {e}")
                ctx.deps.record_tool_usage(
                    "vector_search",
                    {"query": query, "limit": limit},
                    f"Error: {str(e)}",
                    time.time() - start_time
                )
                return ERROR_RECOVERY_PROMPT.format(query=query, error=str(e))
        
        @self.agent.tool  
        async def graph_search(ctx: RunContext[AgentContext], query: str, limit: int = 10) -> str:
            """
            Search the knowledge graph for entities and relationships.
            Use this for finding connections, partnerships, or relationship-based queries.
            
            Args:
                query: Search query for entities and relationships
                limit: Maximum number of results to return
            """
            start_time = time.time()
            
            try:
                # Search entities first
                async with ctx.deps.db_pool.acquire() as conn:
                    entities = await conn.fetch("""
                        SELECT e.id, e.name, e.entity_type, e.description, e.confidence
                        FROM entities e
                        WHERE e.name ILIKE $1 OR e.description ILIKE $1
                        ORDER BY e.confidence DESC
                        LIMIT $2
                    """, f"%{query}%", limit)
                    
                    # If we found entities, get their relationships
                    relationships = []
                    if entities:
                        entity_ids = [e['id'] for e in entities]
                        relationships = await conn.fetch("""
                            SELECT r.id, r.source_entity_id, r.target_entity_id,
                                   r.relationship_type, r.description, r.confidence,
                                   e1.name as source_name, e2.name as target_name
                            FROM relationships r
                            JOIN entities e1 ON r.source_entity_id = e1.id
                            JOIN entities e2 ON r.target_entity_id = e2.id  
                            WHERE r.source_entity_id = ANY($1) OR r.target_entity_id = ANY($1)
                            ORDER BY r.confidence DESC
                            LIMIT $2
                        """, entity_ids, limit)
                        
                execution_time = time.time() - start_time
                
                if not entities and not relationships:
                    ctx.deps.record_tool_usage(
                        "graph_search",
                        {"query": query, "limit": limit},
                        "No entities or relationships found",
                        execution_time
                    )
                    return NO_RESULTS_PROMPT.format(query=query)
                    
                # Format results
                formatted_entities = [
                    {
                        "id": e['id'],
                        "name": e['name'],
                        "type": e['entity_type'],
                        "description": e['description'],
                        "confidence": float(e['confidence']) if e['confidence'] else 0.0
                    }
                    for e in entities
                ]
                
                formatted_relationships = [
                    {
                        "source": r['source_name'],
                        "target": r['target_name'],
                        "type": r['relationship_type'],
                        "description": r['description'],
                        "confidence": float(r['confidence']) if r['confidence'] else 0.0
                    }
                    for r in relationships
                ]
                
                result_summary = f"Found {len(formatted_entities)} entities and {len(formatted_relationships)} relationships"
                ctx.deps.record_tool_usage(
                    "graph_search",
                    {"query": query, "limit": limit},
                    result_summary,
                    execution_time
                )
                
                return json.dumps({
                    "search_type": "graph",
                    "query": query,
                    "entities": formatted_entities,
                    "relationships": formatted_relationships
                })
                
            except Exception as e:
                logger.error(f"Graph search error: {e}")
                ctx.deps.record_tool_usage(
                    "graph_search",
                    {"query": query, "limit": limit},
                    f"Error: {str(e)}",
                    time.time() - start_time
                )
                return ERROR_RECOVERY_PROMPT.format(query=query, error=str(e))
        
        @self.agent.tool
        async def hybrid_search(ctx: RunContext[AgentContext], query: str, limit: int = 10) -> str:
            """
            Perform combined vector and graph search for comprehensive results.
            Use this for complex queries that benefit from both semantic search and relationship analysis.
            
            Args:
                query: Search query for hybrid search
                limit: Maximum number of results per search type
            """
            start_time = time.time()
            
            try:
                # Run both searches concurrently
                vector_task = vector_search(ctx, query, limit // 2)
                graph_task = graph_search(ctx, query, limit // 2)
                
                vector_results, graph_results = await asyncio.gather(
                    vector_task, graph_task, return_exceptions=True
                )
                
                execution_time = time.time() - start_time
                
                # Handle any errors
                if isinstance(vector_results, Exception):
                    vector_results = f"Vector search error: {vector_results}"
                if isinstance(graph_results, Exception):
                    graph_results = f"Graph search error: {graph_results}"
                
                result_summary = "Combined vector and graph search results"
                ctx.deps.record_tool_usage(
                    "hybrid_search",
                    {"query": query, "limit": limit},
                    result_summary,
                    execution_time
                )
                
                return json.dumps({
                    "search_type": "hybrid",
                    "query": query,
                    "vector_results": vector_results,
                    "graph_results": graph_results
                })
                
            except Exception as e:
                logger.error(f"Hybrid search error: {e}")
                ctx.deps.record_tool_usage(
                    "hybrid_search",
                    {"query": query, "limit": limit},
                    f"Error: {str(e)}",
                    time.time() - start_time
                )
                return ERROR_RECOVERY_PROMPT.format(query=query, error=str(e))
        
        @self.agent.tool
        async def get_entity_relationships(ctx: RunContext[AgentContext], entity_name: str, max_depth: int = 2) -> str:
            """
            Get detailed relationship information for a specific entity.
            Use this to explore connections and partnerships of a specific company or person.
            
            Args:
                entity_name: Name of the entity to explore
                max_depth: Maximum relationship depth to traverse
            """
            start_time = time.time()
            
            try:
                async with ctx.deps.db_pool.acquire() as conn:
                    # Find the entity first
                    entity = await conn.fetchrow("""
                        SELECT id, name, entity_type, description
                        FROM entities 
                        WHERE name ILIKE $1
                        ORDER BY confidence DESC
                        LIMIT 1
                    """, f"%{entity_name}%")
                    
                    if not entity:
                        ctx.deps.record_tool_usage(
                            "get_entity_relationships",
                            {"entity_name": entity_name, "max_depth": max_depth},
                            "Entity not found",
                            time.time() - start_time
                        )
                        return f"Entity '{entity_name}' not found in knowledge graph."
                    
                    # Get relationships using the stored procedure
                    relationships = await conn.fetch("""
                        SELECT * FROM get_entity_relationships($1, NULL, $2)
                    """, entity['id'], max_depth)
                    
                execution_time = time.time() - start_time
                
                formatted_relationships = [
                    {
                        "source": r['source_name'],
                        "target": r['target_name'],
                        "type": r['relationship_type'],
                        "description": r['description'],
                        "depth": r['depth']
                    }
                    for r in relationships
                ]
                
                result_summary = f"Found {len(formatted_relationships)} relationships for {entity['name']}"
                ctx.deps.record_tool_usage(
                    "get_entity_relationships",
                    {"entity_name": entity_name, "max_depth": max_depth},
                    result_summary,
                    execution_time
                )
                
                return json.dumps({
                    "entity": {
                        "name": entity['name'],
                        "type": entity['entity_type'],
                        "description": entity['description']
                    },
                    "relationships": formatted_relationships
                })
                
            except Exception as e:
                logger.error(f"Entity relationships error: {e}")
                ctx.deps.record_tool_usage(
                    "get_entity_relationships",
                    {"entity_name": entity_name, "max_depth": max_depth},
                    f"Error: {str(e)}",
                    time.time() - start_time
                )
                return ERROR_RECOVERY_PROMPT.format(query=f"relationships for {entity_name}", error=str(e))
    
    async def chat(self, request: ChatRequest) -> ChatResponse:
        """
        Main chat interface for the agent.
        
        Args:
            request: Chat request with message and optional parameters
            
        Returns:
            ChatResponse with agent's response and metadata
        """
        start_time = time.time()
        
        # Create context
        context = AgentContext(
            db_pool=self.db_pool,
            neo4j_driver=self.neo4j_driver,
            session_id=request.session_id
        )
        
        try:
            # Run the agent
            result = await self.agent.run(
                request.message,
                deps=context,
                message_history=[]  # Could load from database if needed
            )
            
            response_time = time.time() - start_time
            
            return ChatResponse(
                response=result.data,
                session_id=context.session_id,
                tools_used=context.tools_used,
                response_time=response_time
            )
            
        except Exception as e:
            logger.error(f"Agent chat error: {e}")
            return ChatResponse(
                response=ERROR_RECOVERY_PROMPT.format(query=request.message, error=str(e)),
                session_id=context.session_id,
                tools_used=context.tools_used,
                response_time=time.time() - start_time
            )
    
    async def chat_stream(self, request: ChatRequest) -> AsyncGenerator[str, None]:
        """
        Streaming chat interface for the agent.
        
        Args:
            request: Chat request with message and optional parameters
            
        Yields:
            Streamed response chunks
        """
        context = AgentContext(
            db_pool=self.db_pool,
            neo4j_driver=self.neo4j_driver,
            session_id=request.session_id
        )
        
        try:
            # For streaming, we'd need to implement a more sophisticated approach
            # This is a simplified version
            result = await self.agent.run(
                request.message,
                deps=context,
                message_history=[]
            )
            
            # Simulate streaming by chunking the response
            response = result.data
            chunk_size = 50
            for i in range(0, len(response), chunk_size):
                chunk = response[i:i + chunk_size]
                yield f"data: {json.dumps({'content': chunk})}\n\n"
                await asyncio.sleep(0.1)  # Small delay for realistic streaming
                
            # Send tools used information
            yield f"data: {json.dumps({'tools_used': [tool.dict() for tool in context.tools_used]})}\n\n"
            yield "data: [DONE]\n\n"
            
        except Exception as e:
            logger.error(f"Agent streaming error: {e}")
            error_response = ERROR_RECOVERY_PROMPT.format(query=request.message, error=str(e))
            yield f"data: {json.dumps({'content': error_response})}\n\n"
            yield "data: [DONE]\n\n"