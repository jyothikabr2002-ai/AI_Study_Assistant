"""
Ollama Client Module
Manages connection checks, model availability verification, and CrewAI LLM configuration.
Runs 100% locally on Windows without requiring any external cloud APIs.
"""

import os
import requests
from typing import Dict, Any, List, Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class OllamaClient:
    """Manages Ollama local LLM connection and CrewAI LLM initialization."""

    def __init__(self, model_name: Optional[str] = None, base_url: Optional[str] = None):
        """
        Initialize Ollama client.

        Args:
            model_name: Name of the Ollama model (defaults to OLLAMA_MODEL env var or 'llama3.2')
            base_url: Base URL for Ollama service (defaults to OLLAMA_BASE_URL env var or 'http://localhost:11434')
        """
        self.model_name = model_name or os.getenv("OLLAMA_MODEL", "llama3.2").strip()
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).strip().rstrip("/")

    def check_ollama_status(self) -> Dict[str, Any]:
        """
        Checks if Ollama service is active and whether the configured model is available.

        Returns:
            Dictionary containing connection health, model availability, and installed models list.
        """
        tags_url = f"{self.base_url}/api/tags"
        try:
            response = requests.get(tags_url, timeout=3)
            if response.status_code != 200:
                return {
                    "running": False,
                    "model_available": False,
                    "available_models": [],
                    "current_model": self.model_name,
                    "base_url": self.base_url,
                    "error": f"Ollama returned HTTP status {response.status_code}."
                }

            data = response.json()
            models_list = data.get("models", [])
            model_names = [m.get("name", "") for m in models_list]

            # Check if current model exists (e.g. 'llama3.2' matches 'llama3.2:latest' or 'llama3.2')
            current_clean = self.model_name.split(":")[0].lower()
            model_found = any(
                name.lower() == self.model_name.lower() or name.lower().startswith(f"{current_clean}:")
                for name in model_names
            )

            # Suggest fallback if configured model is not found but other models are available
            fallback_model = None
            if not model_found and model_names:
                fallback_model = model_names[0].split(":")[0]

            return {
                "running": True,
                "model_available": model_found,
                "available_models": model_names,
                "current_model": self.model_name,
                "fallback_model": fallback_model,
                "base_url": self.base_url,
                "message": f"Ollama is running. Model '{self.model_name}' is {'ready' if model_found else 'NOT found'}."
            }

        except requests.exceptions.ConnectionError:
            return {
                "running": False,
                "model_available": False,
                "available_models": [],
                "current_model": self.model_name,
                "base_url": self.base_url,
                "error": "Ollama is not running. Please open your PowerShell terminal and run 'ollama serve'."
            }
        except Exception as e:
            return {
                "running": False,
                "model_available": False,
                "available_models": [],
                "current_model": self.model_name,
                "base_url": self.base_url,
                "error": f"Ollama check failed: {str(e)}"
            }

    def get_crewai_llm(
        self,
        model_name: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 1500
    ):
        """
        Creates a CrewAI LLM instance configured for the local Ollama service.

        Args:
            model_name: Optional model override.
            temperature: Sampling temperature (0.1 for maximum factual grounding).
            max_tokens: Maximum tokens in response.

        Returns:
            CrewAI LLM instance.
        """
        from crewai import LLM

        model = model_name or self.model_name
        # Format model string for CrewAI (e.g. 'ollama/llama3.2')
        if not model.startswith("ollama/"):
            formatted_model = f"ollama/{model}"
        else:
            formatted_model = model

        # CrewAI LLM connects to Ollama OpenAI-compatible endpoint or native ollama provider
        llm = LLM(
            model=formatted_model,
            base_url=self.base_url,
            temperature=temperature
        )
        return llm


# Global convenient instance
ollama_client = OllamaClient()
