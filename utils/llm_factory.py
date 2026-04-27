"""
LLM Factory — Provider-agnostic model loader.
Reads llm_config.yaml → returns LangChain chat/embedding models.

Usage:
    from llm_factory import get_chat_model, get_embeddings_model
    llm = get_chat_model()                   # uses active_provider
    llm = get_chat_model(provider="ollama")   # explicit override
"""

import os
import logging
from pathlib import Path
from typing import Any, Optional

import yaml

logger = logging.getLogger(__name__)
CONFIG_PATH = Path(__file__).parent / "llm_config.yaml"



def _load_config(path: Path = CONFIG_PATH) -> dict:
    logger.debug("Loading config from: %s", path.absolute())
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    logger.debug("Config loaded. Defaults max_tokens: %s", config.get("defaults", {}).get("chat", {}).get("max_tokens"))
    return config


def _resolve_api_key(pcfg: dict) -> Optional[str]:
    env_var = pcfg.get("api_key_env")
    if env_var:
        key = os.environ.get(env_var)
        if key:
            return key
        logger.warning("Env var '%s' not set", env_var)
    return pcfg.get("api_key")


def _resolve_base_url(pcfg: dict) -> Optional[str]:
    env_var = pcfg.get("base_url_env")
    if env_var:
        url = os.environ.get(env_var)
        if url:
            return url
    return pcfg.get("base_url")


def _merge_defaults(specific: dict, defaults: dict) -> dict:
    return {**defaults, **specific}


def _get_provider(config: dict, name: Optional[str] = None) -> tuple[str, dict]:
    name = name or config["active_provider"]
    providers = config.get("providers", {})
    if name not in providers:
        raise ValueError(f"Provider '{name}' not found. Available: {', '.join(providers)}")
    return name, providers[name]


# ── Chat Model ─────────────────────────────────────────────────────────────

def get_chat_model(provider: Optional[str] = None, config_path: Path = CONFIG_PATH, **overrides):
    config = _load_config(config_path)
    name, pcfg = _get_provider(config, provider)
    ptype = pcfg.get("type", "openai")
    defaults = config.get("defaults", {}).get("chat", {})
    chat_cfg = _merge_defaults(pcfg.get("chat", {}), defaults)

    api_key = _resolve_api_key(pcfg)
    base_url = _resolve_base_url(pcfg)
    model_name = overrides.pop("model", chat_cfg.get("model") or chat_cfg.get("deployment"))
    temperature = overrides.pop("temperature", chat_cfg.get("temperature", 0))
    max_tokens = overrides.pop("max_tokens", chat_cfg.get("max_tokens", 4096))
    timeout = overrides.pop("request_timeout", chat_cfg.get("request_timeout", 60))
    max_retries = overrides.pop("max_retries", chat_cfg.get("max_retries", 3))

    logger.info("Chat model: provider=%s type=%s model=%s", name, ptype, model_name)
    logger.debug("DEBUG: max_tokens=%s timeout=%s max_retries=%s", max_tokens, timeout, max_retries)
    logger.debug("DEBUG: config_path=%s", config_path)

    if ptype == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model_name, temperature=temperature, max_tokens=max_tokens,
                          api_key=api_key, base_url=base_url, timeout=timeout,
                          max_retries=max_retries, **overrides)

    elif ptype == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model_name, temperature=temperature, max_tokens=max_tokens,
                             api_key=api_key, timeout=timeout, max_retries=max_retries, **overrides)

    elif ptype == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=model_name, base_url=base_url, temperature=temperature,
                          num_predict=max_tokens, **overrides)

    elif ptype == "openai_compatible":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model_name, temperature=temperature, max_tokens=max_tokens,
                          api_key=api_key or "EMPTY", base_url=base_url, timeout=timeout,
                          max_retries=max_retries, **overrides)

    raise ValueError(f"Unknown provider type '{ptype}'")


# ── Embeddings Model ──────────────────────────────────────────────────────

def get_embeddings_model(provider: Optional[str] = None, config_path: Path = CONFIG_PATH, **overrides):
    config = _load_config(config_path)
    name, pcfg = _get_provider(config, provider)
    ptype = pcfg.get("type", "openai")
    emb_cfg = pcfg.get("embeddings", {})

    fallback = emb_cfg.get("fallback_provider")
    if fallback:
        logger.info("Provider '%s' → falling back to '%s' for embeddings", name, fallback)
        return get_embeddings_model(provider=fallback, config_path=config_path, **overrides)

    defaults = config.get("defaults", {}).get("embeddings", {})
    emb_cfg = _merge_defaults(emb_cfg, defaults)

    api_key = _resolve_api_key(pcfg)
    base_url = _resolve_base_url(pcfg)
    model_name = overrides.pop("model", emb_cfg.get("model"))
    timeout = overrides.pop("request_timeout", emb_cfg.get("request_timeout", 30))

    logger.info("Embeddings: provider=%s type=%s model=%s", name, ptype, model_name)

    if ptype in ("openai", "openai_compatible"):
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model=model_name, api_key=api_key or "EMPTY",
                                base_url=base_url, timeout=timeout, **overrides)

    elif ptype == "ollama":
        from langchain_ollama import OllamaEmbeddings
        return OllamaEmbeddings(model=model_name, base_url=base_url, **overrides)

    raise ValueError(f"Unknown provider type '{ptype}' for embeddings")


def list_providers(config_path: Path = CONFIG_PATH) -> list[str]:
    return list(_load_config(config_path).get("providers", {}).keys())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print(f"Active: {_load_config()['active_provider']}")
    print(f"Available: {list_providers()}")
    try:
        llm = get_chat_model()
        print(f"✓ Chat: {llm.__class__.__name__} / {getattr(llm, 'model_name', getattr(llm, 'model', '?'))}")
    except Exception as e:
        print(f"✗ Chat failed: {e}")
