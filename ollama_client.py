"""
ollama_client.py
----------------
Lightweight REST client for communicating with a local Ollama server.
Carries forward the clean HTTP design from Mini-project 1 (Local LLM Playground).
"""

import math
from typing import Any, Dict, List
import requests


class OllamaClient:
    """
    Communicates with Ollama's local HTTP server.
    Default endpoint: http://localhost:11434
    """

    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama3.2:1b"):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.chat_endpoint = f"{self.base_url}/api/chat"
        self.tags_endpoint = f"{self.base_url}/api/tags"

    def list_models(self) -> List[str]:
        """Returns the list of locally installed Ollama model names."""
        try:
            response = requests.get(self.tags_endpoint, timeout=10)
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict):
                raise RuntimeError("Unexpected response format from Ollama /api/tags.")
            return [m["name"] for m in data.get("models", [])]
        except requests.exceptions.ConnectionError as err:
            raise ConnectionError(
                f"Could not connect to Ollama at {self.base_url}. "
                "Start the Ollama service and try again."
            ) from err
        except requests.exceptions.Timeout as err:
            raise RuntimeError(
                f"Ollama /api/tags request timed out at {self.base_url}: {err}"
            ) from err
        except requests.exceptions.HTTPError as err:
            raise RuntimeError(f"Ollama API returned an HTTP error: {err}") from err
        except (requests.exceptions.RequestException, ValueError) as err:
            raise RuntimeError(f"Ollama /api/tags request failed: {err}") from err

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
        stream: bool = False,
    ) -> Dict[str, Any]:
        """
        Sends a conversation payload to Ollama's /api/chat endpoint.

        Notice the lower default temperature (0.2) compared to Mini-project 1 (0.7):
        for RAG, we want the model to stick faithfully to retrieved facts rather
        than invent creative details.
        """
        if stream:
            raise ValueError("Streaming mode is not supported (stream must be False).")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be a finite number >= 0.0")

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "options": {
                "temperature": temperature,
            },
        }

        try:
            response = requests.post(self.chat_endpoint, json=payload, timeout=120)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.ConnectionError as err:
            raise ConnectionError(
                f"Could not connect to Ollama at {self.base_url}. "
                "Is the Ollama service running? Start it from your Start Menu or terminal."
            ) from err
        except requests.exceptions.Timeout as err:
            raise RuntimeError(
                f"Ollama /api/chat request timed out at {self.base_url}: {err}"
            ) from err
        except requests.exceptions.HTTPError as err:
            raise RuntimeError(f"Ollama API returned an HTTP error: {err}") from err
        except (requests.exceptions.RequestException, ValueError) as err:
            raise RuntimeError(f"Ollama /api/chat request failed: {err}") from err


if __name__ == "__main__":
    client = OllamaClient()
    print("Available local Ollama models:", client.list_models())
    result = client.chat(
        messages=[{"role": "user", "content": "In one short sentence, what does RAG stand for in AI?"}],
        temperature=0.0,
    )
    print("Reply:", result["message"]["content"].strip())
