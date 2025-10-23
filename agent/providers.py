"""
LLM Provider abstraction layer for the Agentic RAG Knowledge Graph system.
Supports multiple providers: OpenAI, Anthropic, Gemini, Ollama, OpenRouter.
"""

import asyncio
import os
from typing import Any, Dict, List, Optional, Union, AsyncGenerator
from abc import ABC, abstractmethod
import logging
from pydantic import BaseModel

# Import providers
try:
    import openai
except ImportError:
    openai = None

try:
    import anthropic
except ImportError:
    anthropic = None

try:
    import google.generativeai as genai
except ImportError:
    genai = None

from agent.models import ProviderType, LLMConfig


logger = logging.getLogger(__name__)


class ProviderError(Exception):
    """Base exception for provider-related errors."""
    pass


class Provider(ABC):
    """Abstract base class for LLM providers."""
    
    def __init__(self, config: LLMConfig):
        self.config = config
        self.client = None
        
    @abstractmethod
    async def initialize(self):
        """Initialize the provider client."""
        pass
        
    @abstractmethod
    async def generate(
        self,
        messages: List[Dict[str, str]],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        stream: bool = False,
        **kwargs
    ) -> Union[str, AsyncGenerator[str, None]]:
        """Generate a response from the LLM."""
        pass
        
    @abstractmethod
    async def generate_embedding(self, text: str) -> List[float]:
        """Generate embeddings for text (if supported)."""
        pass
        
    def is_available(self) -> bool:
        """Check if the provider is available and configured."""
        return (
            self.config.api_key and 
            self.config.base_url and 
            self.config.model
        )


class OpenAIProvider(Provider):
    """OpenAI provider implementation."""
    
    async def initialize(self):
        if not openai:
            raise ProviderError("OpenAI library not installed. Run: pip install openai")
            
        self.client = openai.AsyncOpenAI(
            api_key=self.config.api_key,
            base_url=self.config.base_url
        )
        
    async def generate(
        self,
        messages: List[Dict[str, str]],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        stream: bool = False,
        **kwargs
    ) -> Union[str, AsyncGenerator[str, None]]:
        if not self.client:
            await self.initialize()
            
        try:
            response = await self.client.chat.completions.create(
                model=self.config.model,
                messages=messages,
                max_tokens=max_tokens or self.config.max_tokens,
                temperature=temperature or self.config.temperature,
                stream=stream,
                **kwargs
            )
            
            if stream:
                return self._stream_response(response)
            else:
                return response.choices[0].message.content
                
        except Exception as e:
            logger.error(f"OpenAI generation error: {e}")
            raise ProviderError(f"OpenAI generation failed: {e}")
            
    async def _stream_response(self, response) -> AsyncGenerator[str, None]:
        """Handle streaming response from OpenAI."""
        try:
            async for chunk in response:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            logger.error(f"OpenAI streaming error: {e}")
            raise ProviderError(f"OpenAI streaming failed: {e}")
            
    async def generate_embedding(self, text: str) -> List[float]:
        if not self.client:
            await self.initialize()
            
        try:
            response = await self.client.embeddings.create(
                model="text-embedding-3-small",  # Default embedding model
                input=text
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"OpenAI embedding error: {e}")
            raise ProviderError(f"OpenAI embedding failed: {e}")


class AnthropicProvider(Provider):
    """Anthropic Claude provider implementation."""
    
    async def initialize(self):
        if not anthropic:
            raise ProviderError("Anthropic library not installed. Run: pip install anthropic")
            
        self.client = anthropic.AsyncAnthropic(
            api_key=self.config.api_key,
            base_url=self.config.base_url if self.config.base_url != "https://api.anthropic.com" else None
        )
        
    async def generate(
        self,
        messages: List[Dict[str, str]],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        stream: bool = False,
        **kwargs
    ) -> Union[str, AsyncGenerator[str, None]]:
        if not self.client:
            await self.initialize()
            
        try:
            # Convert messages to Anthropic format
            system_message = None
            formatted_messages = []
            
            for msg in messages:
                if msg["role"] == "system":
                    system_message = msg["content"]
                else:
                    formatted_messages.append(msg)
                    
            response = await self.client.messages.create(
                model=self.config.model,
                max_tokens=max_tokens or self.config.max_tokens,
                temperature=temperature or self.config.temperature,
                system=system_message,
                messages=formatted_messages,
                stream=stream,
                **kwargs
            )
            
            if stream:
                return self._stream_response(response)
            else:
                return response.content[0].text
                
        except Exception as e:
            logger.error(f"Anthropic generation error: {e}")
            raise ProviderError(f"Anthropic generation failed: {e}")
            
    async def _stream_response(self, response) -> AsyncGenerator[str, None]:
        """Handle streaming response from Anthropic."""
        try:
            async for chunk in response:
                if chunk.type == "content_block_delta":
                    yield chunk.delta.text
        except Exception as e:
            logger.error(f"Anthropic streaming error: {e}")
            raise ProviderError(f"Anthropic streaming failed: {e}")
            
    async def generate_embedding(self, text: str) -> List[float]:
        # Anthropic doesn't provide embeddings, would need to use another provider
        raise ProviderError("Anthropic doesn't support embeddings. Use OpenAI or other provider for embeddings.")


class GeminiProvider(Provider):
    """Google Gemini provider implementation."""
    
    async def initialize(self):
        if not genai:
            raise ProviderError("Google GenerativeAI library not installed. Run: pip install google-generativeai")
            
        genai.configure(api_key=self.config.api_key)
        self.client = genai.GenerativeModel(self.config.model)
        
    async def generate(
        self,
        messages: List[Dict[str, str]],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        stream: bool = False,
        **kwargs
    ) -> Union[str, AsyncGenerator[str, None]]:
        if not self.client:
            await self.initialize()
            
        try:
            # Convert messages to Gemini format
            prompt = self._format_messages_for_gemini(messages)
            
            generation_config = genai.types.GenerationConfig(
                max_output_tokens=max_tokens or self.config.max_tokens,
                temperature=temperature or self.config.temperature,
            )
            
            if stream:
                response = await self.client.generate_content_async(
                    prompt,
                    generation_config=generation_config,
                    stream=True,
                    **kwargs
                )
                return self._stream_response(response)
            else:
                response = await self.client.generate_content_async(
                    prompt,
                    generation_config=generation_config,
                    **kwargs
                )
                return response.text
                
        except Exception as e:
            logger.error(f"Gemini generation error: {e}")
            raise ProviderError(f"Gemini generation failed: {e}")
            
    def _format_messages_for_gemini(self, messages: List[Dict[str, str]]) -> str:
        """Convert chat messages to Gemini prompt format."""
        formatted = ""
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                formatted += f"System: {content}\n\n"
            elif role == "user":
                formatted += f"Human: {content}\n\n"
            elif role == "assistant":
                formatted += f"Assistant: {content}\n\n"
        return formatted.strip()
        
    async def _stream_response(self, response) -> AsyncGenerator[str, None]:
        """Handle streaming response from Gemini."""
        try:
            async for chunk in response:
                if chunk.text:
                    yield chunk.text
        except Exception as e:
            logger.error(f"Gemini streaming error: {e}")
            raise ProviderError(f"Gemini streaming failed: {e}")
            
    async def generate_embedding(self, text: str) -> List[float]:
        try:
            result = genai.embed_content(
                model="models/embedding-001",
                content=text,
                task_type="retrieval_document"
            )
            return result['embedding']
        except Exception as e:
            logger.error(f"Gemini embedding error: {e}")
            raise ProviderError(f"Gemini embedding failed: {e}")


class OllamaProvider(Provider):
    """Ollama provider implementation (using OpenAI-compatible API)."""
    
    async def initialize(self):
        if not openai:
            raise ProviderError("OpenAI library not installed. Run: pip install openai")
            
        self.client = openai.AsyncOpenAI(
            api_key=self.config.api_key or "ollama",  # Ollama doesn't require real API key
            base_url=self.config.base_url
        )
        
    async def generate(
        self,
        messages: List[Dict[str, str]],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        stream: bool = False,
        **kwargs
    ) -> Union[str, AsyncGenerator[str, None]]:
        if not self.client:
            await self.initialize()
            
        try:
            response = await self.client.chat.completions.create(
                model=self.config.model,
                messages=messages,
                max_tokens=max_tokens or self.config.max_tokens,
                temperature=temperature or self.config.temperature,
                stream=stream,
                **kwargs
            )
            
            if stream:
                return self._stream_response(response)
            else:
                return response.choices[0].message.content
                
        except Exception as e:
            logger.error(f"Ollama generation error: {e}")
            raise ProviderError(f"Ollama generation failed: {e}")
            
    async def _stream_response(self, response) -> AsyncGenerator[str, None]:
        """Handle streaming response from Ollama."""
        try:
            async for chunk in response:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            logger.error(f"Ollama streaming error: {e}")
            raise ProviderError(f"Ollama streaming failed: {e}")
            
    async def generate_embedding(self, text: str) -> List[float]:
        try:
            response = await self.client.embeddings.create(
                model="nomic-embed-text",  # Common Ollama embedding model
                input=text
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"Ollama embedding error: {e}")
            raise ProviderError(f"Ollama embedding failed: {e}")


class ProviderFactory:
    """Factory for creating LLM providers."""
    
    _providers = {
        ProviderType.OPENAI: OpenAIProvider,
        ProviderType.ANTHROPIC: AnthropicProvider,
        ProviderType.GEMINI: GeminiProvider,
        ProviderType.OLLAMA: OllamaProvider,
        ProviderType.OPENROUTER: OpenAIProvider,  # OpenRouter uses OpenAI-compatible API
    }
    
    @classmethod
    def create_provider(cls, config: LLMConfig) -> Provider:
        """Create a provider instance based on configuration."""
        provider_class = cls._providers.get(config.provider)
        if not provider_class:
            raise ProviderError(f"Unsupported provider: {config.provider}")
            
        return provider_class(config)
        
    @classmethod
    def get_available_providers(cls) -> List[ProviderType]:
        """Get list of available providers."""
        available = []
        for provider_type in cls._providers.keys():
            # Basic availability check - could be enhanced
            available.append(provider_type)
        return available


# Configuration helper
def load_provider_config() -> LLMConfig:
    """Load provider configuration from environment variables."""
    provider = os.getenv("LLM_PROVIDER", "openai").lower()
    
    if provider not in [p.value for p in ProviderType]:
        raise ProviderError(f"Invalid provider: {provider}")
        
    return LLMConfig(
        provider=ProviderType(provider),
        base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
        api_key=os.getenv("LLM_API_KEY", ""),
        model=os.getenv("LLM_CHOICE", "gpt-4o-mini"),
        max_tokens=int(os.getenv("LLM_MAX_TOKENS", "2000")),
        temperature=float(os.getenv("LLM_TEMPERATURE", "0.7"))
    )


def load_embedding_config() -> LLMConfig:
    """Load embedding provider configuration from environment variables."""
    provider = os.getenv("EMBEDDING_PROVIDER", "openai").lower()
    
    if provider not in [p.value for p in ProviderType]:
        raise ProviderError(f"Invalid embedding provider: {provider}")
        
    return LLMConfig(
        provider=ProviderType(provider),
        base_url=os.getenv("EMBEDDING_BASE_URL", "https://api.openai.com/v1"),
        api_key=os.getenv("EMBEDDING_API_KEY", ""),
        model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    )