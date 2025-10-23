"""
Interactive command-line interface for the Agentic RAG Knowledge Graph system.
Provides a chat interface with real-time streaming and tool usage visibility.
"""

import asyncio
import argparse
import json
import sys
from typing import Optional, Dict, Any
import httpx
from datetime import datetime

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.text import Text
    from rich.live import Live
    from rich.spinner import Spinner
    from rich.table import Table
    from rich.syntax import Syntax
    from rich.rule import Rule
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False
    print("Warning: 'rich' library not installed. Using basic output.")


class AgenticRAGCLI:
    """Command-line interface for the Agentic RAG system."""
    
    def __init__(self, api_url: str = "http://localhost:8058"):
        """
        Initialize the CLI.
        
        Args:
            api_url: Base URL for the API server
        """
        self.api_url = api_url.rstrip('/')
        self.session_id = f"cli_session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        if RICH_AVAILABLE:
            self.console = Console()
        else:
            self.console = None
            
        self.client = httpx.AsyncClient(timeout=60.0)
    
    async def __aenter__(self):
        """Async context manager entry."""
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.client.aclose()
    
    def print_message(self, message: str, style: Optional[str] = None):
        """Print a message with optional styling."""
        if self.console and RICH_AVAILABLE:
            if style:
                self.console.print(message, style=style)
            else:
                self.console.print(message)
        else:
            print(message)
    
    def print_panel(self, content: str, title: str = None, style: Optional[str] = None):
        """Print content in a panel."""
        if self.console and RICH_AVAILABLE:
            panel = Panel(content, title=title, border_style=style or "blue")
            self.console.print(panel)
        else:
            if title:
                print(f"=== {title} ===")
            print(content)
            if title:
                print("=" * (len(title) + 8))
    
    def print_rule(self, title: str = None):
        """Print a horizontal rule."""
        if self.console and RICH_AVAILABLE:
            self.console.print(Rule(title))
        else:
            print("─" * 60)
            if title:
                print(f" {title} ")
                print("─" * 60)
    
    async def check_health(self) -> bool:
        """Check if the API server is healthy."""
        try:
            response = await self.client.get(f"{self.api_url}/health")
            if response.status_code == 200:
                health_data = response.json()
                return health_data.get("status") == "healthy"
            return False
        except Exception:
            return False
    
    async def send_message(self, message: str) -> Optional[Dict[str, Any]]:
        """
        Send a message to the agent (non-streaming).
        
        Args:
            message: User message
            
        Returns:
            Response data or None if failed
        """
        try:
            payload = {
                "message": message,
                "session_id": self.session_id,
                "max_tokens": 2000,
                "temperature": 0.7
            }
            
            response = await self.client.post(
                f"{self.api_url}/chat",
                json=payload,
                headers={"Content-Type": "application/json"}
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                self.print_message(f"Error: HTTP {response.status_code}", "red")
                return None
                
        except Exception as e:
            self.print_message(f"Error: {e}", "red")
            return None
    
    async def send_message_stream(self, message: str):
        """
        Send a message to the agent with streaming response.
        
        Args:
            message: User message
        """
        try:
            payload = {
                "message": message,
                "session_id": self.session_id,
                "max_tokens": 2000,
                "temperature": 0.7
            }
            
            # Start streaming request
            async with self.client.stream(
                "POST",
                f"{self.api_url}/chat/stream",
                json=payload,
                headers={"Content-Type": "application/json"}
            ) as response:
                
                if response.status_code != 200:
                    self.print_message(f"Error: HTTP {response.status_code}", "red")
                    return
                
                # Process streaming response
                response_text = ""
                tools_used = []
                
                if self.console and RICH_AVAILABLE:
                    with Live(console=self.console, refresh_per_second=10) as live:
                        async for line in response.aiter_lines():
                            if line.startswith("data: "):
                                data_str = line[6:]  # Remove "data: " prefix
                                
                                if data_str.strip() == "[DONE]":
                                    break
                                
                                try:
                                    data = json.loads(data_str)
                                    
                                    if "content" in data:
                                        response_text += data["content"]
                                        live.update(self._create_response_display(response_text))
                                    
                                    elif "tools_used" in data:
                                        tools_used = data["tools_used"]
                                    
                                except json.JSONDecodeError:
                                    continue
                else:
                    # Fallback for no rich library
                    print("\n🤖 Assistant: ", end="", flush=True)
                    async for line in response.aiter_lines():
                        if line.startswith("data: "):
                            data_str = line[6:]
                            
                            if data_str.strip() == "[DONE]":
                                break
                            
                            try:
                                data = json.loads(data_str)
                                
                                if "content" in data:
                                    print(data["content"], end="", flush=True)
                                    response_text += data["content"]
                                
                                elif "tools_used" in data:
                                    tools_used = data["tools_used"]
                                    
                            except json.JSONDecodeError:
                                continue
                    print()  # New line after response
                
                # Display tools used
                if tools_used:
                    self._display_tools_used(tools_used)
                
        except Exception as e:
            self.print_message(f"Streaming error: {e}", "red")
    
    def _create_response_display(self, text: str):
        """Create rich display for streaming response."""
        if not RICH_AVAILABLE:
            return text
            
        return Panel(
            Text(text),
            title="🤖 Assistant",
            border_style="green"
        )
    
    def _display_tools_used(self, tools_used: list):
        """Display information about tools used by the agent."""
        if not tools_used:
            return
            
        if self.console and RICH_AVAILABLE:
            table = Table(title="🛠 Tools Used", border_style="cyan")
            table.add_column("Tool", style="bold")
            table.add_column("Parameters")
            table.add_column("Result", style="dim")
            
            for i, tool in enumerate(tools_used, 1):
                tool_name = tool.get("tool_name", "unknown")
                parameters = tool.get("parameters", {})
                result_summary = tool.get("result_summary", "")
                
                # Format parameters
                param_str = ", ".join([f"{k}={v}" for k, v in parameters.items()])
                if len(param_str) > 40:
                    param_str = param_str[:37] + "..."
                
                table.add_row(
                    f"{i}. {tool_name}",
                    param_str,
                    result_summary
                )
            
            self.console.print(table)
            
        else:
            print(f"\n🛠 Tools Used:")
            for i, tool in enumerate(tools_used, 1):
                tool_name = tool.get("tool_name", "unknown")
                parameters = tool.get("parameters", {})
                result_summary = tool.get("result_summary", "")
                
                print(f"  {i}. {tool_name} ({parameters})")
                if result_summary:
                    print(f"     → {result_summary}")
    
    def display_welcome(self):
        """Display welcome message."""
        welcome_text = """
🤖 Agentic RAG with Knowledge Graph CLI
============================================================

This interactive CLI connects you to an AI agent that combines:
• Vector similarity search across documents
• Knowledge graph relationship queries  
• Hybrid search for comprehensive analysis

The agent specializes in technology companies and AI initiatives.

Commands:
• Type your question and press Enter
• 'help' - Show available commands
• 'health' - Check API connection
• 'clear' - Clear session
• 'exit' or 'quit' - Exit the CLI
        """
        
        if self.console and RICH_AVAILABLE:
            self.console.print(Panel(welcome_text.strip(), border_style="blue"))
        else:
            print(welcome_text)
    
    def display_help(self):
        """Display help information."""
        help_text = """
Available Commands:
==================

Chat Commands:
• Just type your question - The agent will analyze and respond
• Ask about AI companies, partnerships, technologies, etc.

System Commands:
• help - Show this help message
• health - Check API server connection status
• clear - Clear current conversation session  
• stats - Show system statistics (if available)
• exit, quit - Exit the CLI

Example Questions:
• "What are Google's main AI initiatives?"
• "How is Microsoft connected to OpenAI?"
• "Compare AI strategies of FAANG companies"
• "Show me partnerships in the AI industry"

The agent will automatically choose the best search strategy:
• Vector search for semantic content
• Graph search for relationships
• Hybrid search for comprehensive analysis
        """
        
        self.print_panel(help_text.strip(), "Help", "yellow")
    
    async def display_health(self):
        """Display health status."""
        try:
            response = await self.client.get(f"{self.api_url}/health")
            if response.status_code == 200:
                health_data = response.json()
                
                status_color = "green" if health_data.get("status") == "healthy" else "red"
                
                if self.console and RICH_AVAILABLE:
                    table = Table(title="System Health Status")
                    table.add_column("Component", style="bold")
                    table.add_column("Status")
                    
                    table.add_row("API Server", health_data.get("status", "unknown"))
                    table.add_row("Database", "✓ Connected" if health_data.get("database_connected") else "✗ Disconnected")
                    table.add_row("Neo4j", "✓ Connected" if health_data.get("neo4j_connected") else "✗ Disconnected")
                    table.add_row("Version", health_data.get("version", "unknown"))
                    
                    self.console.print(table)
                else:
                    print("System Health Status:")
                    print(f"  API Server: {health_data.get('status', 'unknown')}")
                    print(f"  Database: {'Connected' if health_data.get('database_connected') else 'Disconnected'}")
                    print(f"  Neo4j: {'Connected' if health_data.get('neo4j_connected') else 'Disconnected'}")
                    print(f"  Version: {health_data.get('version', 'unknown')}")
                    
            else:
                self.print_message(f"Health check failed: HTTP {response.status_code}", "red")
                
        except Exception as e:
            self.print_message(f"Cannot connect to API server: {e}", "red")
    
    async def display_stats(self):
        """Display system statistics."""
        try:
            response = await self.client.get(f"{self.api_url}/stats")
            if response.status_code == 200:
                stats = response.json()
                
                if self.console and RICH_AVAILABLE:
                    table = Table(title="System Statistics")
                    table.add_column("Metric", style="bold")
                    table.add_column("Value")
                    
                    doc_stats = stats.get("documents", {})
                    entity_stats = stats.get("entities", {})
                    rel_stats = stats.get("relationships", {})
                    
                    table.add_row("Documents", str(doc_stats.get("document_count", 0)))
                    table.add_row("Chunks", str(doc_stats.get("chunk_count", 0)))
                    table.add_row("Entities", str(entity_stats.get("entity_count", 0)))
                    table.add_row("Entity Types", str(entity_stats.get("entity_types", 0)))
                    table.add_row("Relationships", str(rel_stats.get("relationship_count", 0)))
                    table.add_row("Relationship Types", str(rel_stats.get("relationship_types", 0)))
                    
                    self.console.print(table)
                else:
                    print("System Statistics:")
                    print(f"  Documents: {stats.get('documents', {}).get('document_count', 0)}")
                    print(f"  Chunks: {stats.get('documents', {}).get('chunk_count', 0)}")
                    print(f"  Entities: {stats.get('entities', {}).get('entity_count', 0)}")
                    print(f"  Relationships: {stats.get('relationships', {}).get('relationship_count', 0)}")
                    
            else:
                self.print_message(f"Stats request failed: HTTP {response.status_code}", "red")
                
        except Exception as e:
            self.print_message(f"Cannot get stats: {e}", "red")
    
    def clear_session(self):
        """Clear the current session."""
        self.session_id = f"cli_session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.print_message("Session cleared. Starting fresh conversation.", "green")
    
    async def run_interactive(self):
        """Run the interactive CLI loop."""
        self.display_welcome()
        
        # Check initial health
        if not await self.check_health():
            self.print_message(f"⚠️  Warning: Cannot connect to API server at {self.api_url}", "yellow")
            self.print_message("Make sure the server is running and accessible.", "yellow")
        else:
            self.print_message(f"✅ Connected to: {self.api_url}", "green")
        
        self.print_rule()
        
        while True:
            try:
                # Get user input
                if self.console and RICH_AVAILABLE:
                    user_input = self.console.input("\n[bold blue]You:[/bold blue] ")
                else:
                    user_input = input("\nYou: ")
                
                # Handle empty input
                if not user_input.strip():
                    continue
                
                # Handle commands
                command = user_input.strip().lower()
                
                if command in ['exit', 'quit']:
                    self.print_message("Goodbye! 👋", "green")
                    break
                    
                elif command == 'help':
                    self.display_help()
                    continue
                    
                elif command == 'health':
                    await self.display_health()
                    continue
                    
                elif command == 'clear':
                    self.clear_session()
                    continue
                    
                elif command == 'stats':
                    await self.display_stats()
                    continue
                
                # Send message to agent
                await self.send_message_stream(user_input)
                
                self.print_rule()
                
            except KeyboardInterrupt:
                self.print_message("\n\nGoodbye! 👋", "green")
                break
                
            except EOFError:
                break
                
            except Exception as e:
                self.print_message(f"Unexpected error: {e}", "red")


async def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(description="Agentic RAG Knowledge Graph CLI")
    parser.add_argument("--url", "-u", type=str, default="http://localhost:8058",
                       help="API server URL")
    parser.add_argument("--port", "-p", type=int, help="API server port (overrides URL port)")
    
    args = parser.parse_args()
    
    # Construct API URL
    api_url = args.url
    if args.port:
        # Replace port in URL
        import re
        api_url = re.sub(r':\d+', f':{args.port}', api_url)
        if ':' not in api_url:
            api_url = f"{api_url}:{args.port}"
    
    try:
        async with AgenticRAGCLI(api_url) as cli:
            await cli.run_interactive()
    except KeyboardInterrupt:
        print("\nGoodbye! 👋")


if __name__ == "__main__":
    asyncio.run(main())