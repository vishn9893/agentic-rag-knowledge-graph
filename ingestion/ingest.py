"""
Main document ingestion pipeline for the Agentic RAG Knowledge Graph system.
Handles document processing, chunking, embedding generation, and knowledge graph creation.
"""

import asyncio
import argparse
import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple

import asyncpg
from neo4j import AsyncGraphDatabase
from graphiti import Graphiti

from ingestion.chunker import SemanticChunker, DocumentChunk
from ingestion.embedder import EmbeddingGenerator
from agent.providers import ProviderFactory, load_provider_config, load_embedding_config
from agent.prompts import ENTITY_EXTRACTION_PROMPT, RELATIONSHIP_EXTRACTION_PROMPT


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class IngestionPipeline:
    """Main pipeline for ingesting documents into the RAG + Knowledge Graph system."""
    
    def __init__(
        self,
        db_pool: asyncpg.Pool,
        neo4j_driver,
        chunk_size: int = 600,
        overlap: int = 100,
        use_semantic_chunking: bool = True,
        extract_entities: bool = True
    ):
        """
        Initialize the ingestion pipeline.
        
        Args:
            db_pool: PostgreSQL connection pool
            neo4j_driver: Neo4j driver instance
            chunk_size: Target chunk size in tokens
            overlap: Token overlap between chunks
            use_semantic_chunking: Whether to use semantic chunking
            extract_entities: Whether to extract entities for knowledge graph
        """
        self.db_pool = db_pool
        self.neo4j_driver = neo4j_driver
        
        # Initialize components
        self.chunker = SemanticChunker(
            chunk_size=chunk_size,
            overlap=overlap,
            use_semantic=use_semantic_chunking
        )
        
        self.embedder = EmbeddingGenerator()
        self.extract_entities = extract_entities
        
        # Initialize LLM for entity extraction
        self.llm_provider = None
        if self.extract_entities:
            try:
                config = load_provider_config()
                self.llm_provider = ProviderFactory.create_provider(config)
            except Exception as e:
                logger.warning(f"Could not initialize LLM for entity extraction: {e}")
                self.extract_entities = False
        
        # Initialize Graphiti for knowledge graph
        self.graphiti = None
        if self.extract_entities:
            try:
                self.graphiti = Graphiti(
                    uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
                    user=os.getenv("NEO4J_USER", "neo4j"),
                    password=os.getenv("NEO4J_PASSWORD")
                )
            except Exception as e:
                logger.warning(f"Could not initialize Graphiti: {e}")
                self.graphiti = None
    
    async def initialize(self):
        """Initialize all components."""
        await self.embedder.initialize()
        
        if self.llm_provider:
            await self.llm_provider.initialize()
            
        logger.info("Ingestion pipeline initialized")
    
    async def ingest_document(
        self, 
        filepath: Path, 
        title: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Ingest a single document into the system.
        
        Args:
            filepath: Path to the document file
            title: Optional document title
            metadata: Additional metadata
            
        Returns:
            Dictionary with ingestion results
        """
        start_time = time.time()
        
        try:
            # Read document content
            content = self._read_document(filepath)
            if not content:
                raise ValueError(f"Document is empty: {filepath}")
            
            # Generate content hash for deduplication
            content_hash = hashlib.sha256(content.encode()).hexdigest()
            
            # Check if document already exists
            existing_doc = await self._check_existing_document(filepath.name, content_hash)
            if existing_doc:
                logger.info(f"Document already exists: {filepath.name}")
                return {
                    "status": "skipped",
                    "reason": "already_exists",
                    "document_id": existing_doc["id"]
                }
            
            logger.info(f"Ingesting document: {filepath.name} ({len(content)} chars)")
            
            # Create document record
            document_id = await self._create_document_record(
                filename=filepath.name,
                title=title or filepath.stem,
                content_hash=content_hash,
                file_size=len(content),
                metadata=metadata or {}
            )
            
            # Chunk the document
            chunks = await self.chunker.chunk_document(content, filepath.name, metadata)
            logger.info(f"Created {len(chunks)} chunks")
            
            # Generate embeddings for chunks
            chunk_texts = [chunk.content for chunk in chunks]
            embeddings = await self.embedder.generate_embeddings_batch(chunk_texts)
            
            # Store chunks with embeddings
            chunk_ids = await self._store_chunks(document_id, chunks, embeddings)
            
            # Extract entities and relationships for knowledge graph
            entities_count = 0
            relationships_count = 0
            
            if self.extract_entities and self.llm_provider:
                try:
                    entities_count, relationships_count = await self._extract_knowledge_graph(
                        content, chunk_ids
                    )
                except Exception as e:
                    logger.error(f"Knowledge graph extraction failed: {e}")
            
            processing_time = time.time() - start_time
            
            result = {
                "status": "success",
                "document_id": document_id,
                "chunks_created": len(chunks),
                "entities_extracted": entities_count,
                "relationships_created": relationships_count,
                "processing_time": processing_time
            }
            
            logger.info(f"Successfully ingested {filepath.name}: {result}")
            return result
            
        except Exception as e:
            logger.error(f"Failed to ingest {filepath}: {e}")
            return {
                "status": "error",
                "error": str(e),
                "processing_time": time.time() - start_time
            }
    
    async def ingest_directory(
        self, 
        directory: Path,
        pattern: str = "*.md",
        recursive: bool = True
    ) -> Dict[str, Any]:
        """
        Ingest all documents in a directory.
        
        Args:
            directory: Directory containing documents
            pattern: File pattern to match
            recursive: Whether to search recursively
            
        Returns:
            Dictionary with overall ingestion results
        """
        start_time = time.time()
        
        # Find all matching files
        if recursive:
            files = list(directory.rglob(pattern))
        else:
            files = list(directory.glob(pattern))
        
        if not files:
            logger.warning(f"No files found matching {pattern} in {directory}")
            return {
                "status": "no_files",
                "files_found": 0,
                "processing_time": time.time() - start_time
            }
        
        logger.info(f"Found {len(files)} files to ingest")
        
        # Process files
        results = []
        successful = 0
        failed = 0
        skipped = 0
        
        for filepath in files:
            try:
                result = await self.ingest_document(filepath)
                results.append({
                    "file": str(filepath),
                    **result
                })
                
                if result["status"] == "success":
                    successful += 1
                elif result["status"] == "skipped":
                    skipped += 1
                else:
                    failed += 1
                    
            except Exception as e:
                logger.error(f"Failed to process {filepath}: {e}")
                results.append({
                    "file": str(filepath),
                    "status": "error",
                    "error": str(e)
                })
                failed += 1
        
        total_time = time.time() - start_time
        
        summary = {
            "status": "completed",
            "files_found": len(files),
            "successful": successful,
            "failed": failed,
            "skipped": skipped,
            "total_processing_time": total_time,
            "results": results
        }
        
        logger.info(f"Directory ingestion completed: {summary}")
        return summary
    
    def _read_document(self, filepath: Path) -> str:
        """Read document content from file."""
        try:
            # Try different encodings
            encodings = ['utf-8', 'utf-8-sig', 'latin-1', 'cp1252']
            
            for encoding in encodings:
                try:
                    with open(filepath, 'r', encoding=encoding) as f:
                        content = f.read().strip()
                        if content:
                            return content
                except UnicodeDecodeError:
                    continue
            
            raise ValueError(f"Could not decode file with any supported encoding: {filepath}")
            
        except Exception as e:
            logger.error(f"Failed to read {filepath}: {e}")
            raise
    
    async def _check_existing_document(self, filename: str, content_hash: str) -> Optional[Dict]:
        """Check if document already exists in database."""
        async with self.db_pool.acquire() as conn:
            return await conn.fetchrow("""
                SELECT id, filename, content_hash, created_at
                FROM documents 
                WHERE filename = $1 AND content_hash = $2
            """, filename, content_hash)
    
    async def _create_document_record(
        self,
        filename: str,
        title: str,
        content_hash: str,
        file_size: int,
        metadata: Dict[str, Any]
    ) -> int:
        """Create document record in database."""
        async with self.db_pool.acquire() as conn:
            document_id = await conn.fetchval("""
                INSERT INTO documents (filename, title, content_hash, file_size, metadata)
                VALUES ($1, $2, $3, $4, $5)
                RETURNING id
            """, filename, title, content_hash, file_size, json.dumps(metadata))
            
        return document_id
    
    async def _store_chunks(
        self,
        document_id: int,
        chunks: List[DocumentChunk],
        embeddings: List[List[float]]
    ) -> List[int]:
        """Store document chunks with embeddings in database."""
        chunk_ids = []
        
        async with self.db_pool.acquire() as conn:
            for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
                chunk_id = await conn.fetchval("""
                    INSERT INTO chunks (
                        document_id, chunk_index, content, embedding, 
                        token_count, metadata
                    )
                    VALUES ($1, $2, $3, $4, $5, $6)
                    RETURNING id
                """, 
                    document_id,
                    chunk.chunk_index, 
                    chunk.content,
                    embedding,
                    chunk.token_count,
                    json.dumps(chunk.metadata)
                )
                chunk_ids.append(chunk_id)
        
        return chunk_ids
    
    async def _extract_knowledge_graph(
        self, 
        content: str, 
        chunk_ids: List[int]
    ) -> Tuple[int, int]:
        """
        Extract entities and relationships for knowledge graph.
        
        Args:
            content: Full document content
            chunk_ids: List of chunk IDs for reference
            
        Returns:
            Tuple of (entities_count, relationships_count)
        """
        try:
            # Extract entities
            entities = await self._extract_entities(content)
            logger.info(f"Extracted {len(entities)} entities")
            
            # Store entities in database and get IDs
            entity_ids = await self._store_entities(entities, chunk_ids)
            
            # Extract relationships
            relationships = await self._extract_relationships(content, entities)
            logger.info(f"Extracted {len(relationships)} relationships")
            
            # Store relationships in database
            relationship_ids = await self._store_relationships(relationships, entity_ids, chunk_ids)
            
            # Add to Graphiti knowledge graph if available
            if self.graphiti:
                await self._add_to_graphiti(entities, relationships, content)
            
            return len(entities), len(relationships)
            
        except Exception as e:
            logger.error(f"Knowledge graph extraction failed: {e}")
            return 0, 0
    
    async def _extract_entities(self, content: str) -> List[Dict[str, Any]]:
        """Extract entities from document content using LLM."""
        if not self.llm_provider:
            return []
            
        try:
            prompt = ENTITY_EXTRACTION_PROMPT.format(text=content[:4000])  # Limit for API
            
            messages = [
                {"role": "system", "content": "You are an expert at extracting entities from technology documents."},
                {"role": "user", "content": prompt}
            ]
            
            response = await self.llm_provider.generate(messages, temperature=0.3)
            
            # Parse response
            data = json.loads(response)
            return data.get("entities", [])
            
        except Exception as e:
            logger.error(f"Entity extraction failed: {e}")
            return []
    
    async def _extract_relationships(
        self, 
        content: str, 
        entities: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Extract relationships between entities using LLM."""
        if not self.llm_provider or not entities:
            return []
            
        try:
            entity_names = [e["name"] for e in entities]
            prompt = RELATIONSHIP_EXTRACTION_PROMPT.format(
                entities=entity_names,
                text=content[:4000]  # Limit for API
            )
            
            messages = [
                {"role": "system", "content": "You are an expert at identifying relationships between entities."},
                {"role": "user", "content": prompt}
            ]
            
            response = await self.llm_provider.generate(messages, temperature=0.3)
            
            # Parse response
            data = json.loads(response)
            return data.get("relationships", [])
            
        except Exception as e:
            logger.error(f"Relationship extraction failed: {e}")
            return []
    
    async def _store_entities(
        self, 
        entities: List[Dict[str, Any]], 
        chunk_ids: List[int]
    ) -> Dict[str, int]:
        """Store entities in database and return name->id mapping."""
        entity_ids = {}
        
        async with self.db_pool.acquire() as conn:
            for entity in entities:
                name = entity.get("name", "")
                entity_type = entity.get("type", "unknown")
                description = entity.get("description", "")
                confidence = entity.get("confidence", 0.0)
                
                # Use UPSERT to handle duplicates
                entity_id = await conn.fetchval("""
                    INSERT INTO entities (name, entity_type, description, confidence, source_chunks)
                    VALUES ($1, $2, $3, $4, $5)
                    ON CONFLICT (name, entity_type) 
                    DO UPDATE SET 
                        description = COALESCE(EXCLUDED.description, entities.description),
                        confidence = GREATEST(EXCLUDED.confidence, entities.confidence),
                        source_chunks = entities.source_chunks || EXCLUDED.source_chunks,
                        updated_at = NOW()
                    RETURNING id
                """, name, entity_type, description, confidence, chunk_ids)
                
                entity_ids[name] = entity_id
        
        return entity_ids
    
    async def _store_relationships(
        self, 
        relationships: List[Dict[str, Any]], 
        entity_ids: Dict[str, int],
        chunk_ids: List[int]
    ) -> List[int]:
        """Store relationships in database."""
        relationship_ids = []
        
        async with self.db_pool.acquire() as conn:
            for rel in relationships:
                source_name = rel.get("source", "")
                target_name = rel.get("target", "")
                rel_type = rel.get("type", "related")
                description = rel.get("description", "")
                confidence = rel.get("confidence", 0.0)
                
                # Get entity IDs
                source_id = entity_ids.get(source_name)
                target_id = entity_ids.get(target_name)
                
                if not source_id or not target_id:
                    logger.warning(f"Missing entity IDs for relationship: {source_name} -> {target_name}")
                    continue
                
                # Generate embedding for relationship if possible
                rel_embedding = None
                if description:
                    try:
                        rel_embedding = await self.embedder.generate_embedding(description)
                    except Exception as e:
                        logger.warning(f"Failed to generate relationship embedding: {e}")
                
                # Store relationship
                rel_id = await conn.fetchval("""
                    INSERT INTO relationships (
                        source_entity_id, target_entity_id, relationship_type,
                        description, embedding, confidence, source_chunks
                    )
                    VALUES ($1, $2, $3, $4, $5, $6, $7)
                    ON CONFLICT (source_entity_id, target_entity_id, relationship_type)
                    DO UPDATE SET
                        description = COALESCE(EXCLUDED.description, relationships.description),
                        confidence = GREATEST(EXCLUDED.confidence, relationships.confidence),
                        source_chunks = relationships.source_chunks || EXCLUDED.source_chunks,
                        updated_at = NOW()
                    RETURNING id
                """, source_id, target_id, rel_type, description, rel_embedding, confidence, chunk_ids)
                
                relationship_ids.append(rel_id)
        
        return relationship_ids
    
    async def _add_to_graphiti(
        self, 
        entities: List[Dict[str, Any]], 
        relationships: List[Dict[str, Any]],
        content: str
    ):
        """Add entities and relationships to Graphiti knowledge graph."""
        if not self.graphiti:
            return
            
        try:
            # Add content to Graphiti for temporal knowledge graph
            await self.graphiti.add_episode(
                content,
                entities=entities,
                relationships=relationships
            )
            logger.info("Added episode to Graphiti knowledge graph")
            
        except Exception as e:
            logger.error(f"Failed to add to Graphiti: {e}")
    
    async def clean_database(self):
        """Clean all data from the database."""
        async with self.db_pool.acquire() as conn:
            await conn.execute("DELETE FROM relationships")
            await conn.execute("DELETE FROM entities")
            await conn.execute("DELETE FROM chunks")
            await conn.execute("DELETE FROM documents")
            
        logger.info("Database cleaned")


async def create_database_pool() -> asyncpg.Pool:
    """Create PostgreSQL connection pool."""
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise ValueError("DATABASE_URL environment variable is required")
        
    return await asyncpg.create_pool(database_url, min_size=2, max_size=10)


async def create_neo4j_driver():
    """Create Neo4j driver."""
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD")
    
    if not password:
        raise ValueError("NEO4J_PASSWORD environment variable is required")
        
    return AsyncGraphDatabase.driver(uri, auth=(user, password))


async def main():
    """Main ingestion function."""
    parser = argparse.ArgumentParser(description="Ingest documents into Agentic RAG Knowledge Graph")
    parser.add_argument("--directory", "-d", type=str, default="documents", 
                       help="Directory containing documents to ingest")
    parser.add_argument("--pattern", "-p", type=str, default="*.md",
                       help="File pattern to match")
    parser.add_argument("--chunk-size", type=int, default=600,
                       help="Target chunk size in tokens")
    parser.add_argument("--overlap", type=int, default=100,
                       help="Token overlap between chunks")
    parser.add_argument("--no-semantic", action="store_true",
                       help="Disable semantic chunking")
    parser.add_argument("--no-entities", action="store_true", 
                       help="Disable entity extraction")
    parser.add_argument("--clean", action="store_true",
                       help="Clean database before ingestion")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Enable verbose logging")
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Load environment variables
    from dotenv import load_dotenv
    load_dotenv()
    
    try:
        # Initialize connections
        db_pool = await create_database_pool()
        neo4j_driver = await create_neo4j_driver()
        
        # Initialize pipeline
        pipeline = IngestionPipeline(
            db_pool=db_pool,
            neo4j_driver=neo4j_driver,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            use_semantic_chunking=not args.no_semantic,
            extract_entities=not args.no_entities
        )
        
        await pipeline.initialize()
        
        # Clean database if requested
        if args.clean:
            await pipeline.clean_database()
        
        # Ingest documents
        documents_dir = Path(args.directory)
        if not documents_dir.exists():
            logger.error(f"Documents directory not found: {documents_dir}")
            return
        
        result = await pipeline.ingest_directory(
            directory=documents_dir,
            pattern=args.pattern
        )
        
        print(f"\nIngestion completed:")
        print(f"  Files found: {result['files_found']}")
        print(f"  Successful: {result['successful']}")
        print(f"  Failed: {result['failed']}")
        print(f"  Skipped: {result['skipped']}")
        print(f"  Total time: {result['total_processing_time']:.2f}s")
        
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        return 1
    
    finally:
        if 'db_pool' in locals():
            await db_pool.close()
        if 'neo4j_driver' in locals():
            await neo4j_driver.close()
    
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(asyncio.run(main()))