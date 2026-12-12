import os
from typing import Any, Dict, Optional
from dotenv import load_dotenv

PLACEHOLDER_KEYS = {
    "",
    "your_langsmith_api_key_here",
    "your_langchain_api_key_here",
}

_AUTO_DISABLED_TRACING = False


def _is_valid_key(value: Optional[str]) -> bool:
    if not value:
        return False
    return value.strip() not in PLACEHOLDER_KEYS


def configure_langsmith(override: bool = False) -> Dict[str, Any]:
    """
    Load environment variables from .env and configure LangSmith tracing.

    Supports both LANGSMITH_* and legacy LANGCHAIN_* variables.
    Tracing is enabled only when a non-placeholder API key is present
    and tracing is not explicitly disabled.
    """
    global _AUTO_DISABLED_TRACING
    load_dotenv(override=override)

    api_key = os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY") or ""
    project = (
        os.getenv("LANGSMITH_PROJECT")
        or os.getenv("LANGCHAIN_PROJECT")
        or "ecommerce-ai-recommender"
    ).strip()
    endpoint = (
        os.getenv("LANGSMITH_ENDPOINT")
        or os.getenv("LANGCHAIN_ENDPOINT")
        or "https://api.smith.langchain.com"
    ).strip()
    raw_tracing = os.getenv("LANGSMITH_TRACING") or os.getenv("LANGCHAIN_TRACING_V2")

    has_api_key = _is_valid_key(api_key)
    explicitly_disabled = (
        not _AUTO_DISABLED_TRACING
        and (raw_tracing or "").strip().lower() in {"false", "0", "no", "off"}
    )
    enabled = has_api_key and not explicitly_disabled

    if enabled:
        _AUTO_DISABLED_TRACING = False
        clean_key = api_key.strip()
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGSMITH_API_KEY"] = clean_key
        os.environ["LANGCHAIN_API_KEY"] = clean_key
        os.environ["LANGSMITH_PROJECT"] = project
        os.environ["LANGCHAIN_PROJECT"] = project
        os.environ["LANGSMITH_ENDPOINT"] = endpoint
        os.environ["LANGCHAIN_ENDPOINT"] = endpoint
    else:
        _AUTO_DISABLED_TRACING = not explicitly_disabled
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"

    try:
        import langsmith.utils as ls_utils

        if hasattr(ls_utils.get_env_var, "cache_clear"):
            ls_utils.get_env_var.cache_clear()
        if hasattr(ls_utils.get_tracer_project, "cache_clear"):
            ls_utils.get_tracer_project.cache_clear()
    except Exception:
        pass

    return {
        "enabled": enabled,
        "has_api_key": has_api_key,
        "project": project,
        "endpoint": endpoint,
    }


def get_langsmith_run_config(
    source: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build LangGraph runnable config with source tags and metadata for LangSmith."""
    run_metadata: Dict[str, Any] = {"source": source}
    if metadata:
        run_metadata.update(metadata)

    return {
        "run_name": f"ecommerce_recommendation_{source}",
        "tags": ["ecommerce-ai", source],
        "metadata": run_metadata,
    }


def flush_langsmith_traces() -> None:
    """Flush any buffered LangSmith traces without raising on network issues."""
    try:
        from langchain_core.tracers.langchain import wait_for_all_tracers

        wait_for_all_tracers()
    except Exception:
        pass
