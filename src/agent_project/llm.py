"""Minimal live and mock model clients. Build your agent around this interface."""

import base64
import json
import mimetypes
import os
import re
import time
from collections import deque
from pathlib import Path
from typing import Any, Protocol
from urllib.request import Request, urlopen

from dotenv import load_dotenv

# Chat-template tokens that some providers leak instead of a parsed tool call.
_TEMPLATE_MARKERS = ("<|channel>", "<tool_call|>", "<|tool_call>", "<end_of_turn>")
_SUMMED_USAGE = ("prompt_tokens", "completion_tokens", "total_tokens", "cost")
_GEMMA4_TOOL_CALL_RE = re.compile(
    r"<\|tool_call>\s*call:([A-Za-z0-9_]+)\s*\{(.*?)\}\s*(?:<\|?tool_call\|?>|</tool_call>)",
    re.DOTALL,
)


def _parse_gemma4_args(raw_body: str) -> dict[str, Any]:
    """Parsuje argumenty Gemmy 4 typu `content:<|"|>...<|"|>,filename:<|"|>a.md<|"|>`."""
    text = raw_body.strip()
    if not text:
        return {}

    # Próba standardowego JSON jako ścieżka szybka
    try:
        parsed = json.loads("{" + text + "}")
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    result: dict[str, Any] = {}
    i = 0
    n = len(text)
    while i < n:
        while i < n and text[i] in " \t\r\n,":
            i += 1
        if i >= n:
            break
        colon = text.find(":", i)
        if colon == -1:
            break
        key = text[i:colon].strip().strip("\"'")
        i = colon + 1
        while i < n and text[i] in " \t\r\n":
            i += 1
        if not key or i >= n:
            break

        if text.startswith('<|"|>', i):
            i += 5
            end = text.find('<|"|>', i)
            if end == -1:
                value: Any = text[i:]
                i = n
            else:
                value = text[i:end]
                i = end + 5
        elif text[i] in ('"', "'"):
            quote = text[i]
            i += 1
            buf: list[str] = []
            while i < n:
                ch = text[i]
                if ch == "\\" and i + 1 < n:
                    buf.append(text[i + 1])
                    i += 2
                    continue
                if ch == quote:
                    i += 1
                    break
                buf.append(ch)
                i += 1
            value = "".join(buf)
        else:
            comma = text.find(",", i)
            raw_val = (text[i:] if comma == -1 else text[i:comma]).strip()
            i = n if comma == -1 else comma + 1
            low = raw_val.lower()
            if low == "true":
                value = True
            elif low == "false":
                value = False
            elif low == "null":
                value = None
            else:
                try:
                    value = json.loads(raw_val)
                except json.JSONDecodeError:
                    value = raw_val
        result[key] = value
    return result


def parse_gemma4_tool_calls(raw_text: str) -> tuple[str, list[dict[str, Any]]]:
    """Wyciąga natywne wywołania `<|tool_call>call:name{...}<tool_call|>` z tekstu Gemmy 4."""
    if not raw_text or "<|tool_call>" not in raw_text:
        return raw_text, []

    calls: list[dict[str, Any]] = []
    for idx, match in enumerate(_GEMMA4_TOOL_CALL_RE.finditer(raw_text), start=1):
        name = match.group(1).strip()
        args = _parse_gemma4_args(match.group(2))
        calls.append(
            {
                "id": f"call_gemma4_{idx}",
                "name": name,
                "arguments": json.dumps(args, ensure_ascii=False),
            }
        )
    if not calls:
        return raw_text, []

    cleaned = _GEMMA4_TOOL_CALL_RE.sub("", raw_text).strip()
    return cleaned, calls


OPENROUTER_DEFAULT_MODELS: list[tuple[str, str]] = [
    ("openrouter/free", "OpenRouter Free Router (automatyczny wybór darmowego modelu)"),
    ("google/gemma-4-26b-a4b-it", "Google Gemma 4 26B A4B (model kursowy)"),
]

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_DEFAULT_MODELS: list[tuple[str, str]] = [
    ("gemini-3.5-flash-lite", "Gemini 3.5 Flash-Lite (zalecany, szybki + narzędzia)"),
    ("gemini-3.1-flash-lite", "Gemini 3.1 Flash-Lite (szybki zapasowy)"),
    ("gemini-flash-lite-latest", "Gemini Flash-Lite Latest (alias najnowszej wersji)"),
    ("gemini-3.5-flash", "Gemini 3.5 Flash (pełny model, wolniejszy)"),
]


class ModelClient(Protocol):
    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]: ...


def image_part(path: str | Path) -> dict[str, Any]:
    """Content part for a local image, used next to a text part in one message."""
    path = Path(path)
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    data = base64.b64encode(path.read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}


def is_broken_reply(text: str | None, tool_calls: list | None) -> bool:
    """An empty reply or leaked template tokens is a provider failure."""
    if tool_calls:
        return False
    return not (text or "").strip() or any(m in text for m in _TEMPLATE_MARKERS)


def _extract_tool_call_dict(call: Any) -> dict[str, Any]:
    """Konwertuje obiekt tool_call z OpenAI SDK na dict z zachowaniem extra_content (np. Gemini thought_signature)."""
    item: dict[str, Any] = {
        "id": call.id,
        "name": call.function.name,
        "arguments": call.function.arguments,
    }
    extra = getattr(call, "model_extra", None)
    if isinstance(extra, dict) and extra.get("extra_content") is not None:
        item["extra_content"] = extra["extra_content"]
    else:
        direct_extra = getattr(call, "extra_content", None)
        if direct_extra is not None:
            item["extra_content"] = direct_extra
    return item


class OpenRouterClient:
    def __init__(self, model: str | None = None, max_tokens: int = 1024) -> None:
        load_dotenv()
        api_key = os.getenv("OPENROUTER_API_KEY")
        self.model = model or os.getenv("MODEL_NAME")
        self.max_tokens = max_tokens
        if not api_key or not self.model:
            raise ValueError("Set OPENROUTER_API_KEY and MODEL_NAME in .env")
        from openai import OpenAI

        self.client = OpenAI(
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            timeout=60.0,
            max_retries=1,
            default_headers={
                "HTTP-Referer": os.getenv("OPENROUTER_SITE_URL", "https://localhost"),
                "X-Title": os.getenv("OPENROUTER_APP_NAME", "LoomVault AI"),
            },
        )

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        request: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "extra_body": {"usage": {"include": True}},
        }
        if tools:
            request["tools"] = tools

        started = time.perf_counter()
        response = self.client.chat.completions.create(**request)
        usage = response.usage.model_dump() if response.usage else {}
        retried_after = None
        message = response.choices[0].message
        if is_broken_reply(message.content, message.tool_calls):
            # Retry once on another provider; the model itself did not fail.
            retried_after = getattr(response, "provider", None)
            if retried_after:
                request["extra_body"] = {
                    **request["extra_body"],
                    "provider": {"ignore": [retried_after]},
                }
            response = self.client.chat.completions.create(**request)
            message = response.choices[0].message
            retry_usage = response.usage.model_dump() if response.usage else {}
            for key in _SUMMED_USAGE:
                usage[key] = (usage.get(key) or 0) + (retry_usage.get(key) or 0)

        return {
            "text": message.content,
            "tool_calls": [
                _extract_tool_call_dict(call) for call in message.tool_calls or []
            ],
            "finish_reason": response.choices[0].finish_reason,
            "model": response.model,
            "provider": getattr(response, "provider", None),
            "retried_after": retried_after,
            "latency_ms": round((time.perf_counter() - started) * 1000),
            "usage": usage,
        }


class MockClient:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = deque(responses)

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        del messages, tools
        if not self.responses:
            raise RuntimeError("Mock response queue is empty")
        return self.responses.popleft()


def get_openrouter_key_status() -> tuple[bool, str]:
    """Sprawdza, czy klucz OPENROUTER_API_KEY jest ustawiony i zwraca zamaskowany skrót."""
    load_dotenv(override=True)
    api_key = (os.getenv("OPENROUTER_API_KEY") or "").strip()
    if not api_key:
        return False, "Brak klucza w pliku .env"
    if len(api_key) <= 12:
        return True, "Skonfigurowany (***)"
    return True, f"Skonfigurowany ({api_key[:9]}...{api_key[-4:]})"


def get_configured_openrouter_model() -> str:
    """Zwraca domyślny model OpenRouter z .env lub 'openrouter/free'."""
    load_dotenv(override=True)
    return (os.getenv("MODEL_NAME") or "").strip() or "openrouter/free"


def _mask_api_key(api_key: str) -> tuple[bool, str]:
    cleaned = api_key.strip()
    if not cleaned:
        return False, "Brak klucza w pliku .env"
    if len(cleaned) <= 12:
        return True, "Skonfigurowany (***)"
    return True, f"Skonfigurowany ({cleaned[:6]}...{cleaned[-4:]})"


def get_gemini_key_status(env_path: Path | None = None) -> tuple[bool, str]:
    """Sprawdza, czy GEMINI_API_KEY jest ustawiony i zwraca zamaskowany skrót."""
    if env_path is not None and env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("GEMINI_API_KEY="):
                return _mask_api_key(line.split("=", 1)[1])
        return False, "Brak klucza w pliku .env"
    load_dotenv(override=True)
    return _mask_api_key(os.getenv("GEMINI_API_KEY") or "")


def get_configured_gemini_model() -> str:
    """Zwraca domyślny model Gemini z .env lub 'gemini-3.5-flash-lite'."""
    load_dotenv(override=True)
    return (os.getenv("GEMINI_MODEL") or "").strip() or "gemini-3.5-flash-lite"


def save_provider_api_key(
    provider: str,
    api_key: str,
    model: str | None = None,
    env_path: Path | None = None,
) -> Path:
    """Bezpiecznie zapisuje klucz API dla wybranego dostawcy (`gemini` lub `openrouter`) w .env."""
    key_var_map = {
        "gemini": ("GEMINI_API_KEY", "GEMINI_MODEL"),
        "openrouter": ("OPENROUTER_API_KEY", "MODEL_NAME"),
    }
    norm = provider.strip().lower()
    if norm not in key_var_map:
        raise ValueError(f"Nieobsługiwany dostawca: {provider}")
    key_var, model_var = key_var_map[norm]

    target = env_path or Path(".env")
    cleaned_key = api_key.strip()
    if not cleaned_key:
        raise ValueError("Klucz API nie może być pusty.")

    lines: list[str] = []
    if target.exists():
        lines = [
            line
            for line in target.read_text(encoding="utf-8").splitlines()
            if not line.startswith(f"{key_var}=")
            and not (model is not None and line.startswith(f"{model_var}="))
        ]
    lines.append(f"{key_var}={cleaned_key}")
    if model is not None and model.strip():
        lines.append(f"{model_var}={model.strip()}")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.environ[key_var] = cleaned_key
    if model is not None and model.strip():
        os.environ[model_var] = model.strip()
    return target


def save_gemini_api_key(
    api_key: str,
    model: str | None = None,
    env_path: Path | None = None,
) -> Path:
    """Bezpiecznie zapisuje lub aktualizuje GEMINI_API_KEY (i opcjonalnie GEMINI_MODEL) w .env."""
    return save_provider_api_key("gemini", api_key, model=model, env_path=env_path)


class GeminiClient:
    """Klient Google Gemini przez oficjalny endpoint OpenAI-compatible API."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        max_tokens: int = 4096,
    ) -> None:
        load_dotenv(override=True)
        resolved_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
        self.model = (model or get_configured_gemini_model()).strip()
        self.max_tokens = max_tokens
        if not resolved_key:
            raise ValueError("Brak GEMINI_API_KEY w pliku .env.")
        from openai import OpenAI

        self.client = OpenAI(
            api_key=resolved_key,
            base_url=GEMINI_BASE_URL,
            timeout=90.0,
            max_retries=1,
        )

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        request: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": self.max_tokens,
        }
        if tools:
            request["tools"] = tools

        started = time.perf_counter()
        response = self.client.chat.completions.create(**request)
        message = response.choices[0].message

        tool_calls = [
            _extract_tool_call_dict(call) for call in message.tool_calls or []
        ]
        return {
            "text": message.content,
            "tool_calls": tool_calls,
            "finish_reason": response.choices[0].finish_reason,
            "model": self.model,
            "provider": "gemini",
            "latency_ms": round((time.perf_counter() - started) * 1000),
            "usage": response.usage.model_dump() if response.usage else {},
        }


def fetch_openrouter_models(
    free_only: bool = False,
    tools_only: bool = False,
    timeout: float = 10.0,
) -> list[dict[str, Any]]:
    """Pobiera listę dostępnych modeli z publicznego katalogu OpenRouter API."""
    req = Request(
        "https://openrouter.ai/api/v1/models",
        headers={"User-Agent": "LoomVault-AI/0.1"},
    )
    with urlopen(req, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))

    models: list[dict[str, Any]] = []
    for item in payload.get("data", []):
        model_id = str(item.get("id") or "")
        if not model_id:
            continue
        pricing = item.get("pricing") or {}
        is_free = (
            model_id == "openrouter/free"
            or model_id.endswith(":free")
            or (
                str(pricing.get("prompt", "")) in {"0", "0.0"}
                and str(pricing.get("completion", "")) in {"0", "0.0"}
            )
        )
        if free_only and not is_free:
            continue

        supported_params = item.get("supported_parameters") or []
        supports_tools = "tools" in supported_params
        if tools_only and not supports_tools and model_id != "openrouter/free":
            continue

        models.append(
            {
                "id": model_id,
                "name": str(item.get("name") or model_id),
                "is_free": is_free,
                "supports_tools": supports_tools,
            }
        )

    priority_ids = {
        m_id: idx for idx, (m_id, _) in enumerate(OPENROUTER_DEFAULT_MODELS)
    }
    models.sort(
        key=lambda m: (
            0 if m["id"] in priority_ids else (1 if m["is_free"] else 2),
            priority_ids.get(m["id"], 999),
            m["id"].lower(),
        )
    )
    return models


def get_available_local_models(models_dir: Path | None = None) -> list[Path]:
    """Zwraca listę dostępnych skwantyzowanych modeli GGUF w folderze models/."""
    target_dir = models_dir or Path("models")
    if not target_dir.exists():
        return []
    return sorted(target_dir.glob("*.gguf"))


class LocalOpenAIClient:
    """Klient łączący się z lokalnym serwerem modeli (Ollama, LM Studio, llama-server)."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        model: str = "gemma",
        api_key: str = "local",
        max_tokens: int = 1024,
    ) -> None:
        self.model = model
        self.max_tokens = max_tokens
        from openai import OpenAI

        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=120.0,
            max_retries=1,
        )

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        request: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": self.max_tokens,
        }
        if tools:
            request["tools"] = tools

        started = time.perf_counter()
        response = self.client.chat.completions.create(**request)
        message = response.choices[0].message

        tool_calls = []
        for call in message.tool_calls or []:
            tool_calls.append(
                {
                    "id": call.id,
                    "name": call.function.name,
                    "arguments": call.function.arguments,
                }
            )

        return {
            "text": message.content,
            "tool_calls": tool_calls,
            "finish_reason": response.choices[0].finish_reason,
            "model": self.model,
            "provider": "local_server",
            "latency_ms": round((time.perf_counter() - started) * 1000),
            "usage": response.usage.model_dump() if response.usage else {},
        }


class LocalGGUFClient:
    """Bezpośredni klient ładujący plik .gguf za pomocą biblioteki llama-cpp-python."""

    def __init__(
        self,
        model_path: str | Path,
        n_ctx: int = 4096,
        n_gpu_layers: int = 0,
        max_tokens: int = 1024,
    ) -> None:
        self.model_path = Path(model_path)
        self.max_tokens = max_tokens
        try:
            from llama_cpp import Llama  # type: ignore[import-untyped]
        except ImportError as err:
            raise RuntimeError(
                f"Aby załadować bezpośrednio model GGUF ({self.model_path.name}), "
                "zainstaluj pakiet llama-cpp-python lub uruchom model przez lokalny serwer "
                "(Ollama, LM Studio) i wybierz LocalOpenAIClient."
            ) from err

        if not self.model_path.exists():
            raise FileNotFoundError(f"Plik modelu nie istnieje: {self.model_path}")

        self.llm = Llama(
            model_path=str(self.model_path),
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            verbose=False,
        )

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        kwargs: dict[str, Any] = {
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": 0.0,
        }
        if tools:
            kwargs["tools"] = tools

        response = self.llm.create_chat_completion(**kwargs)
        choice = response["choices"][0]
        msg = choice.get("message", {})

        raw_content = msg.get("content") or ""
        tool_calls = []
        for call in msg.get("tool_calls", []):
            func = call.get("function", {})
            tool_calls.append(
                {
                    "id": call.get("id", "call_local"),
                    "name": func.get("name"),
                    "arguments": func.get("arguments", "{}"),
                }
            )

        # Fallback dla modeli Gemma 4, które emitują <|tool_call>call:... zamiast OpenAI tool_calls
        cleaned_text = raw_content
        if tools and not tool_calls and raw_content:
            cleaned_text, parsed_calls = parse_gemma4_tool_calls(raw_content)
            if parsed_calls:
                tool_calls = parsed_calls

        return {
            "text": cleaned_text,
            "tool_calls": tool_calls,
            "finish_reason": choice.get("finish_reason"),
            "model": self.model_path.name,
            "provider": "local_gguf",
            "latency_ms": round((time.perf_counter() - started) * 1000),
            "usage": response.get("usage", {}),
        }
