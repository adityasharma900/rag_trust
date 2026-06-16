"""Minimal Ollama REST client."""
import requests


def generate(model: str, prompt: str, url: str = "http://localhost:11434",
             temperature: float = 0.0, max_tokens: int = 200, timeout: int = 300) -> str:
    """Single completion via Ollama /api/generate. Returns response text."""
    r = requests.post(
        f"{url}/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        },
        timeout=timeout,
    )
    r.raise_for_status()
    return r.json()["response"].strip()


def check_available(url: str = "http://localhost:11434") -> list[str]:
    """Return list of locally available model tags (raises if Ollama not running)."""
    r = requests.get(f"{url}/api/tags", timeout=10)
    r.raise_for_status()
    return [m["name"] for m in r.json().get("models", [])]


if __name__ == "__main__":
    print("Available models:", check_available())
