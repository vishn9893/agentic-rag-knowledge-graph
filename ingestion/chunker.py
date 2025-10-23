"""
Semantic chunking module for the Agentic RAG Knowledge Graph system.
Intelligently splits documents into semantically coherent chunks.
"""

import asyncio
import json
import logging
import re
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass

from agent.providers import ProviderFactory, load_provider_config
from agent.prompts import SEMANTIC_CHUNKING_PROMPT


logger = logging.getLogger(__name__)


@dataclass
class ChunkSplit:
    """Represents a semantic split point in a document."""
    position: int
    reason: str
    confidence: float = 0.0


@dataclass  
class DocumentChunk:
    """Represents a document chunk with metadata."""
    content: str
    start_position: int
    end_position: int
    chunk_index: int
    token_count: int
    metadata: Dict[str, Any]


class SemanticChunker:
    """Handles intelligent document chunking using LLM-based analysis."""
    
    def __init__(
        self, 
        chunk_size: int = 600,
        overlap: int = 100,
        min_chunk_size: int = 200,
        max_chunk_size: int = 1200,
        use_semantic: bool = True
    ):
        """
        Initialize the semantic chunker.
        
        Args:
            chunk_size: Target chunk size in tokens
            overlap: Number of tokens to overlap between chunks
            min_chunk_size: Minimum allowed chunk size
            max_chunk_size: Maximum allowed chunk size  
            use_semantic: Whether to use semantic analysis for splitting
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self.use_semantic = use_semantic
        
        # Initialize LLM provider for semantic analysis
        self.provider = None
        if self.use_semantic:
            try:
                config = load_provider_config()
                self.provider = ProviderFactory.create_provider(config)
            except Exception as e:
                logger.warning(f"Could not initialize LLM for semantic chunking: {e}")
                self.use_semantic = False
    
    async def chunk_document(
        self, 
        content: str, 
        filename: str = None,
        metadata: Dict[str, Any] = None
    ) -> List[DocumentChunk]:
        """
        Split a document into semantically coherent chunks.
        
        Args:
            content: Document content to chunk
            filename: Optional filename for metadata
            metadata: Additional metadata to include
            
        Returns:
            List of document chunks
        """
        if not content or not content.strip():
            return []
            
        logger.info(f"Chunking document: {filename or 'unnamed'} ({len(content)} chars)")
        
        # Initialize metadata
        chunk_metadata = metadata or {}
        chunk_metadata.update({
            "filename": filename,
            "total_length": len(content),
            "chunking_strategy": "semantic" if self.use_semantic else "simple"
        })
        
        try:
            if self.use_semantic and self.provider:
                chunks = await self._semantic_chunking(content, chunk_metadata)
            else:
                chunks = await self._simple_chunking(content, chunk_metadata)
                
            logger.info(f"Created {len(chunks)} chunks for {filename or 'document'}")
            return chunks
            
        except Exception as e:
            logger.error(f"Chunking failed for {filename}: {e}")
            # Fallback to simple chunking
            return await self._simple_chunking(content, chunk_metadata)
    
    async def _semantic_chunking(
        self, 
        content: str, 
        metadata: Dict[str, Any]
    ) -> List[DocumentChunk]:
        """
        Perform semantic chunking using LLM analysis.
        
        Args:
            content: Document content
            metadata: Chunk metadata
            
        Returns:
            List of semantically coherent chunks
        """
        # First, get potential split points from LLM
        split_points = await self._identify_semantic_splits(content)
        
        # Convert split points to chunks
        chunks = []
        start_pos = 0
        
        for i, split in enumerate(split_points):
            # Extract chunk content
            chunk_content = content[start_pos:split.position].strip()
            
            if len(chunk_content) >= self.min_chunk_size:
                # Calculate token count (approximate)
                token_count = self._estimate_tokens(chunk_content)
                
                # Create chunk
                chunk = DocumentChunk(
                    content=chunk_content,
                    start_position=start_pos,
                    end_position=split.position,
                    chunk_index=len(chunks),
                    token_count=token_count,
                    metadata={
                        **metadata,
                        "split_reason": split.reason,
                        "split_confidence": split.confidence,
                        "semantic_chunk": True
                    }
                )
                chunks.append(chunk)
                
                # Update start position with overlap
                start_pos = max(0, split.position - self.overlap)
        
        # Handle remaining content
        if start_pos < len(content):
            remaining_content = content[start_pos:].strip()
            if len(remaining_content) >= self.min_chunk_size:
                chunk = DocumentChunk(
                    content=remaining_content,
                    start_position=start_pos,
                    end_position=len(content),
                    chunk_index=len(chunks),
                    token_count=self._estimate_tokens(remaining_content),
                    metadata={
                        **metadata,
                        "split_reason": "document_end",
                        "semantic_chunk": True
                    }
                )
                chunks.append(chunk)
        
        return chunks
    
    async def _simple_chunking(
        self, 
        content: str, 
        metadata: Dict[str, Any]
    ) -> List[DocumentChunk]:
        """
        Perform simple token-based chunking.
        
        Args:
            content: Document content
            metadata: Chunk metadata
            
        Returns:
            List of token-based chunks
        """
        chunks = []
        words = content.split()
        
        # Estimate tokens per word (rough approximation)
        tokens_per_word = 1.3
        target_words = int(self.chunk_size / tokens_per_word)
        overlap_words = int(self.overlap / tokens_per_word)
        
        start_idx = 0
        chunk_index = 0
        
        while start_idx < len(words):
            # Determine end index
            end_idx = min(start_idx + target_words, len(words))
            
            # Extract chunk words
            chunk_words = words[start_idx:end_idx]
            chunk_content = ' '.join(chunk_words)
            
            # Calculate positions in original text
            start_pos = len(' '.join(words[:start_idx]))
            end_pos = start_pos + len(chunk_content)
            
            # Create chunk
            chunk = DocumentChunk(
                content=chunk_content,
                start_position=start_pos,
                end_position=end_pos,
                chunk_index=chunk_index,
                token_count=self._estimate_tokens(chunk_content),
                metadata={
                    **metadata,
                    "split_reason": "token_limit",
                    "semantic_chunk": False
                }
            )
            chunks.append(chunk)
            
            # Move to next chunk with overlap
            start_idx = max(start_idx + target_words - overlap_words, start_idx + 1)
            chunk_index += 1
            
            # Break if we're not making progress
            if start_idx >= end_idx:
                break
        
        return chunks
    
    async def _identify_semantic_splits(self, content: str) -> List[ChunkSplit]:
        """
        Use LLM to identify semantic split points in the document.
        
        Args:
            content: Document content to analyze
            
        Returns:
            List of semantic split points
        """
        try:
            if not self.provider:
                await self.provider.initialize()
                
            # Prepare prompt
            prompt = SEMANTIC_CHUNKING_PROMPT.format(text=content)
            
            # Get LLM response
            messages = [
                {"role": "system", "content": "You are an expert at document analysis and semantic chunking."},
                {"role": "user", "content": prompt}
            ]
            
            response = await self.provider.generate(messages, temperature=0.3)
            
            # Parse response
            splits = self._parse_split_response(response, content)
            
            # Validate and sort splits
            valid_splits = []
            for split in splits:
                if 0 <= split.position <= len(content):
                    valid_splits.append(split)
                    
            valid_splits.sort(key=lambda x: x.position)
            
            # Ensure splits respect chunk size constraints
            filtered_splits = self._filter_splits_by_size(valid_splits, content)
            
            return filtered_splits
            
        except Exception as e:
            logger.error(f"Semantic split identification failed: {e}")
            return self._fallback_splits(content)
    
    def _parse_split_response(self, response: str, content: str) -> List[ChunkSplit]:
        """
        Parse LLM response to extract split points.
        
        Args:
            response: LLM response containing split information
            content: Original content for validation
            
        Returns:
            List of parsed split points
        """
        splits = []
        
        try:
            # Try to parse as JSON
            data = json.loads(response)
            split_data = data.get("splits", [])
            
            for split_info in split_data:
                position = split_info.get("position", 0)
                reason = split_info.get("reason", "semantic_boundary")
                confidence = split_info.get("confidence", 0.5)
                
                splits.append(ChunkSplit(
                    position=position,
                    reason=reason,
                    confidence=confidence
                ))
                
        except json.JSONDecodeError:
            # Fallback: try to extract positions from text
            logger.warning("Could not parse LLM response as JSON, attempting text extraction")
            
            # Look for numbers that might be positions
            import re
            numbers = re.findall(r'\b(\d+)\b', response)
            
            for i, num_str in enumerate(numbers):
                position = int(num_str)
                if 0 <= position <= len(content):
                    splits.append(ChunkSplit(
                        position=position,
                        reason=f"extracted_position_{i}",
                        confidence=0.3
                    ))
        
        return splits
    
    def _filter_splits_by_size(
        self, 
        splits: List[ChunkSplit], 
        content: str
    ) -> List[ChunkSplit]:
        """
        Filter splits to ensure chunk sizes are within acceptable ranges.
        
        Args:
            splits: List of proposed split points
            content: Document content
            
        Returns:
            Filtered list of split points
        """
        if not splits:
            return []
            
        filtered_splits = []
        last_position = 0
        
        for split in splits:
            chunk_size = split.position - last_position
            
            # Check if chunk would be too small
            if chunk_size >= self.min_chunk_size:
                # Check if chunk would be too large
                if chunk_size <= self.max_chunk_size:
                    filtered_splits.append(split)
                    last_position = split.position
                else:
                    # Split large chunks further
                    additional_splits = self._split_large_chunk(
                        last_position, split.position, content
                    )
                    filtered_splits.extend(additional_splits)
                    last_position = split.position
        
        return filtered_splits
    
    def _split_large_chunk(
        self, 
        start_pos: int, 
        end_pos: int, 
        content: str
    ) -> List[ChunkSplit]:
        """
        Split a chunk that's too large into smaller pieces.
        
        Args:
            start_pos: Start position of large chunk
            end_pos: End position of large chunk  
            content: Document content
            
        Returns:
            List of split points for the large chunk
        """
        splits = []
        chunk_content = content[start_pos:end_pos]
        
        # Simple approach: split on paragraph boundaries or sentences
        paragraphs = chunk_content.split('\n\n')
        current_pos = start_pos
        
        for para in paragraphs[:-1]:  # Exclude last paragraph
            current_pos += len(para) + 2  # +2 for '\n\n'
            
            if current_pos - start_pos >= self.chunk_size:
                splits.append(ChunkSplit(
                    position=current_pos,
                    reason="paragraph_boundary_size_limit",
                    confidence=0.6
                ))
                
        return splits
    
    def _fallback_splits(self, content: str) -> List[ChunkSplit]:
        """
        Generate fallback split points when semantic analysis fails.
        
        Args:
            content: Document content
            
        Returns:
            List of simple split points
        """
        splits = []
        
        # Split on paragraph boundaries
        position = 0
        for match in re.finditer(r'\n\s*\n', content):
            if position > 0 and match.start() - position >= self.min_chunk_size:
                splits.append(ChunkSplit(
                    position=match.start(),
                    reason="paragraph_boundary_fallback",
                    confidence=0.4
                ))
                position = match.start()
        
        return splits
    
    def _estimate_tokens(self, text: str) -> int:
        """
        Estimate the number of tokens in a text string.
        
        Args:
            text: Text to analyze
            
        Returns:
            Estimated token count
        """
        # Simple estimation: roughly 1.3 tokens per word
        word_count = len(text.split())
        return int(word_count * 1.3)
    
    def get_chunking_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the chunking configuration.
        
        Returns:
            Dictionary with chunking statistics
        """
        return {
            "chunk_size": self.chunk_size,
            "overlap": self.overlap,
            "min_chunk_size": self.min_chunk_size,
            "max_chunk_size": self.max_chunk_size,
            "use_semantic": self.use_semantic,
            "provider_available": self.provider is not None
        }


# Utility functions
async def chunk_text(
    content: str,
    chunk_size: int = 600,
    overlap: int = 100,
    use_semantic: bool = True,
    filename: str = None
) -> List[DocumentChunk]:
    """
    Convenience function to chunk text content.
    
    Args:
        content: Text content to chunk
        chunk_size: Target chunk size in tokens
        overlap: Token overlap between chunks
        use_semantic: Whether to use semantic chunking
        filename: Optional filename for metadata
        
    Returns:
        List of document chunks
    """
    chunker = SemanticChunker(
        chunk_size=chunk_size,
        overlap=overlap,
        use_semantic=use_semantic
    )
    
    return await chunker.chunk_document(content, filename)