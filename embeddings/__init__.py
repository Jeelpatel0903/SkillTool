from .base_embedder import BaseEmbedder
from .local_embedder import LocalEmbedder
from .openai_embedder import OpenAIEmbedder
from .voyage_embedder import VoyageEmbedder


def get_embedder(config: dict) -> BaseEmbedder:
    provider = config.get("provider", "local")
    if provider == "local":
        cfg = config.get("local", {})
        return LocalEmbedder(
            model=cfg.get("model", "nomic-embed-text"),
            base_url=cfg.get("base_url", "http://localhost:11434"),
        )
    elif provider == "openai":
        cfg = config.get("openai", {})
        import os
        api_key = os.getenv(cfg.get("api_key_env", "OPENAI_API_KEY"), "")
        return OpenAIEmbedder(model=cfg.get("model", "text-embedding-3-small"), api_key=api_key)
    elif provider == "voyage":
        cfg = config.get("voyage", {})
        import os
        api_key = os.getenv(cfg.get("api_key_env", "VOYAGE_API_KEY"), "")
        return VoyageEmbedder(model=cfg.get("model", "voyage-code-2"), api_key=api_key)
    else:
        raise ValueError(f"Unknown embedding provider: {provider}")


__all__ = ["BaseEmbedder", "LocalEmbedder", "OpenAIEmbedder", "VoyageEmbedder", "get_embedder"]
