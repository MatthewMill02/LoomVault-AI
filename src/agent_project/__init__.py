"""Student agent project."""

from agent_project.llm import (
    OPENROUTER_DEFAULT_MODELS,
    LocalGGUFClient,
    LocalOpenAIClient,
    MockClient,
    ModelClient,
    OpenRouterClient,
    fetch_openrouter_models,
    get_available_local_models,
    get_configured_openrouter_model,
    get_openrouter_key_status,
    image_part,
)
from agent_project.tracing import append_trace

__all__ = [
    "OPENROUTER_DEFAULT_MODELS",
    "LocalGGUFClient",
    "LocalOpenAIClient",
    "MockClient",
    "ModelClient",
    "OpenRouterClient",
    "append_trace",
    "fetch_openrouter_models",
    "get_available_local_models",
    "get_configured_openrouter_model",
    "get_openrouter_key_status",
    "image_part",
]
