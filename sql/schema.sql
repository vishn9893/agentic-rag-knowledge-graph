-- Agentic RAG Knowledge Graph Database Schema
-- This schema supports both vector search and knowledge graph functionality
-- with PostgreSQL and pgvector extension

-- Drop all tables if they exist (for clean setup)
DROP TABLE IF EXISTS documents CASCADE;
DROP TABLE IF EXISTS chunks CASCADE;
DROP TABLE IF EXISTS entities CASCADE;
DROP TABLE IF EXISTS relationships CASCADE;
DROP TABLE IF EXISTS chat_sessions CASCADE;

-- Drop indexes and functions if they exist
DROP INDEX IF EXISTS idx_chunks_embedding;
DROP INDEX IF EXISTS idx_chunks_document_id;
DROP INDEX IF EXISTS idx_entities_name;
DROP INDEX IF EXISTS idx_entities_type;
DROP INDEX IF EXISTS idx_relationships_source;
DROP INDEX IF EXISTS idx_relationships_target;
DROP FUNCTION IF EXISTS match_chunks CASCADE;
DROP FUNCTION IF EXISTS search_entities CASCADE;

-- Enable required extensions
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE EXTENSION IF NOT EXISTS btree_gin;

-- Documents table - stores metadata about ingested documents
CREATE TABLE documents (
    id SERIAL PRIMARY KEY,
    filename VARCHAR(255) NOT NULL UNIQUE,
    title VARCHAR(500),
    content_hash VARCHAR(64) NOT NULL,
    file_size INTEGER,
    created_at TIMESTAMP DEFAULT NOW(),
    updated_at TIMESTAMP DEFAULT NOW(),
    metadata JSONB DEFAULT '{}'
);

-- Chunks table - stores document chunks with embeddings for vector search
-- NOTE: Adjust embedding dimension based on your model:
-- - OpenAI text-embedding-3-small: 1536 dimensions
-- - Nomic embed-text (Ollama): 768 dimensions
-- - OpenAI text-embedding-ada-002: 1536 dimensions
CREATE TABLE chunks (
    id SERIAL PRIMARY KEY,
    document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    embedding VECTOR(1536), -- Adjust dimension as needed
    token_count INTEGER,
    created_at TIMESTAMP DEFAULT NOW(),
    metadata JSONB DEFAULT '{}',
    CONSTRAINT unique_document_chunk UNIQUE (document_id, chunk_index)
);

-- Entities table - stores extracted entities from documents
CREATE TABLE entities (
    id SERIAL PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    entity_type VARCHAR(100) NOT NULL,
    description TEXT,
    properties JSONB DEFAULT '{}',
    source_chunks INTEGER[] DEFAULT '{}',
    confidence FLOAT DEFAULT 0.0,
    created_at TIMESTAMP DEFAULT NOW(),
    updated_at TIMESTAMP DEFAULT NOW(),
    CONSTRAINT unique_entity_name_type UNIQUE (name, entity_type)
);

-- Relationships table - stores relationships between entities
-- NOTE: Adjust embedding dimension for relationship embeddings
CREATE TABLE relationships (
    id SERIAL PRIMARY KEY,
    source_entity_id INTEGER REFERENCES entities(id) ON DELETE CASCADE,
    target_entity_id INTEGER REFERENCES entities(id) ON DELETE CASCADE,
    relationship_type VARCHAR(100) NOT NULL,
    description TEXT,
    properties JSONB DEFAULT '{}',
    embedding VECTOR(1536), -- Adjust dimension as needed
    confidence FLOAT DEFAULT 0.0,
    source_chunks INTEGER[] DEFAULT '{}',
    created_at TIMESTAMP DEFAULT NOW(),
    updated_at TIMESTAMP DEFAULT NOW(),
    CONSTRAINT unique_relationship UNIQUE (source_entity_id, target_entity_id, relationship_type)
);

-- Chat sessions table - stores conversation history
CREATE TABLE chat_sessions (
    id SERIAL PRIMARY KEY,
    session_id VARCHAR(255) NOT NULL UNIQUE,
    messages JSONB DEFAULT '[]',
    created_at TIMESTAMP DEFAULT NOW(),
    updated_at TIMESTAMP DEFAULT NOW()
);

-- Create indexes for optimal performance

-- Chunk vector similarity search (most important for RAG)
CREATE INDEX idx_chunks_embedding ON chunks USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);

-- Document and chunk lookups
CREATE INDEX idx_chunks_document_id ON chunks(document_id);
CREATE INDEX idx_chunks_token_count ON chunks(token_count);
CREATE INDEX idx_documents_filename ON documents(filename);
CREATE INDEX idx_documents_created_at ON documents(created_at);

-- Entity search indexes
CREATE INDEX idx_entities_name ON entities USING gin (name gin_trgm_ops);
CREATE INDEX idx_entities_type ON entities(entity_type);
CREATE INDEX idx_entities_name_type ON entities(name, entity_type);
CREATE INDEX idx_entities_created_at ON entities(created_at);

-- Relationship search indexes
CREATE INDEX idx_relationships_source ON relationships(source_entity_id);
CREATE INDEX idx_relationships_target ON relationships(target_entity_id);
CREATE INDEX idx_relationships_type ON relationships(relationship_type);
CREATE INDEX idx_relationships_embedding ON relationships USING ivfflat (embedding vector_cosine_ops) WITH (lists = 50);

-- Chat session indexes
CREATE INDEX idx_chat_sessions_session_id ON chat_sessions(session_id);
CREATE INDEX idx_chat_sessions_created_at ON chat_sessions(created_at);

-- JSON indexes for metadata searches
CREATE INDEX idx_chunks_metadata ON chunks USING gin (metadata);
CREATE INDEX idx_entities_properties ON entities USING gin (properties);
CREATE INDEX idx_relationships_properties ON relationships USING gin (properties);

-- Vector similarity search function for chunks
CREATE OR REPLACE FUNCTION match_chunks(
    query_embedding VECTOR(1536), -- Adjust dimension as needed
    match_threshold FLOAT DEFAULT 0.7,
    match_count INT DEFAULT 10
)
RETURNS TABLE (
    id INT,
    document_id INT,
    content TEXT,
    similarity FLOAT,
    metadata JSONB
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    SELECT
        c.id,
        c.document_id,
        c.content,
        1 - (c.embedding <=> query_embedding) AS similarity,
        c.metadata
    FROM chunks c
    WHERE c.embedding IS NOT NULL
    AND 1 - (c.embedding <=> query_embedding) > match_threshold
    ORDER BY c.embedding <=> query_embedding
    LIMIT match_count;
END;
$$;

-- Entity search function with fuzzy matching
CREATE OR REPLACE FUNCTION search_entities(
    search_term TEXT,
    entity_types TEXT[] DEFAULT NULL,
    match_count INT DEFAULT 10
)
RETURNS TABLE (
    id INT,
    name VARCHAR(255),
    entity_type VARCHAR(100),
    description TEXT,
    similarity FLOAT
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    SELECT
        e.id,
        e.name,
        e.entity_type,
        e.description,
        similarity(e.name, search_term) AS similarity
    FROM entities e
    WHERE (entity_types IS NULL OR e.entity_type = ANY(entity_types))
    AND (
        e.name ILIKE '%' || search_term || '%'
        OR e.description ILIKE '%' || search_term || '%'
        OR similarity(e.name, search_term) > 0.3
    )
    ORDER BY similarity(e.name, search_term) DESC, e.name
    LIMIT match_count;
END;
$$;

-- Relationship search function
CREATE OR REPLACE FUNCTION get_entity_relationships(
    entity_id INT,
    relationship_types TEXT[] DEFAULT NULL,
    max_depth INT DEFAULT 2
)
RETURNS TABLE (
    source_id INT,
    target_id INT,
    source_name VARCHAR(255),
    target_name VARCHAR(255),
    relationship_type VARCHAR(100),
    description TEXT,
    depth INT
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    WITH RECURSIVE entity_graph AS (
        -- Base case: direct relationships
        SELECT
            r.source_entity_id,
            r.target_entity_id,
            e1.name AS source_name,
            e2.name AS target_name,
            r.relationship_type,
            r.description,
            1 AS depth
        FROM relationships r
        JOIN entities e1 ON r.source_entity_id = e1.id
        JOIN entities e2 ON r.target_entity_id = e2.id
        WHERE (r.source_entity_id = entity_id OR r.target_entity_id = entity_id)
        AND (relationship_types IS NULL OR r.relationship_type = ANY(relationship_types))
        
        UNION ALL
        
        -- Recursive case: relationships of connected entities
        SELECT
            r.source_entity_id,
            r.target_entity_id,
            e1.name AS source_name,
            e2.name AS target_name,
            r.relationship_type,
            r.description,
            eg.depth + 1
        FROM relationships r
        JOIN entities e1 ON r.source_entity_id = e1.id
        JOIN entities e2 ON r.target_entity_id = e2.id
        JOIN entity_graph eg ON (
            r.source_entity_id = eg.target_entity_id
            OR r.target_entity_id = eg.source_entity_id
        )
        WHERE eg.depth < max_depth
        AND (relationship_types IS NULL OR r.relationship_type = ANY(relationship_types))
        AND r.source_entity_id != entity_id
        AND r.target_entity_id != entity_id
    )
    SELECT DISTINCT * FROM entity_graph ORDER BY depth, source_name, target_name;
END;
$$;

-- Update timestamp function
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ language 'plpgsql';

-- Create triggers for updated_at columns
CREATE TRIGGER update_documents_updated_at BEFORE UPDATE ON documents FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();
CREATE TRIGGER update_entities_updated_at BEFORE UPDATE ON entities FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();
CREATE TRIGGER update_relationships_updated_at BEFORE UPDATE ON relationships FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();
CREATE TRIGGER update_chat_sessions_updated_at BEFORE UPDATE ON chat_sessions FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

-- Create sample views for easier querying

-- View for document statistics
CREATE VIEW document_stats AS
SELECT
    d.id,
    d.filename,
    d.title,
    COUNT(c.id) AS chunk_count,
    SUM(c.token_count) AS total_tokens,
    d.created_at
FROM documents d
LEFT JOIN chunks c ON d.id = c.document_id
GROUP BY d.id, d.filename, d.title, d.created_at;

-- View for entity relationship counts
CREATE VIEW entity_relationship_stats AS
SELECT
    e.id,
    e.name,
    e.entity_type,
    COUNT(r1.id) + COUNT(r2.id) AS relationship_count,
    COUNT(r1.id) AS outgoing_relationships,
    COUNT(r2.id) AS incoming_relationships
FROM entities e
LEFT JOIN relationships r1 ON e.id = r1.source_entity_id
LEFT JOIN relationships r2 ON e.id = r2.target_entity_id
GROUP BY e.id, e.name, e.entity_type;

-- Grant necessary permissions (adjust based on your user setup)
-- GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA public TO your_app_user;
-- GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA public TO your_app_user;
-- GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA public TO your_app_user;

-- Insert sample data for testing (optional)
-- This will be replaced by actual ingestion
INSERT INTO documents (filename, title, content_hash, file_size, metadata) VALUES
('sample.md', 'Sample Document', 'abc123', 1024, '{"source": "sample"}');

COMMENT ON TABLE documents IS 'Stores metadata about ingested documents';
COMMENT ON TABLE chunks IS 'Document chunks with embeddings for vector similarity search';
COMMENT ON TABLE entities IS 'Extracted entities from documents for knowledge graph';
COMMENT ON TABLE relationships IS 'Relationships between entities with embeddings';
COMMENT ON TABLE chat_sessions IS 'Chat conversation history and context';

COMMENT ON FUNCTION match_chunks IS 'Vector similarity search for document chunks';
COMMENT ON FUNCTION search_entities IS 'Fuzzy search for entities with similarity scoring';
COMMENT ON FUNCTION get_entity_relationships IS 'Recursive relationship traversal for knowledge graph queries';