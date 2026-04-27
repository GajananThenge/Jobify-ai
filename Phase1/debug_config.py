#!/usr/bin/env python
"""Debug config resolution in Phase1."""

from pathlib import Path
import yaml

CONFIG_PATH = Path(__file__).parent / "llm_config.yaml"

with open(CONFIG_PATH, encoding="utf-8") as f:
    config = yaml.safe_load(f)

name = config["active_provider"]
pcfg = config["providers"][name]
defaults = config.get("defaults", {}).get("chat", {})

print(f"Provider: {name}")
print(f"Provider chat config: {pcfg.get('chat', {})}")
print(f"Defaults chat config: {defaults}")

# Simulate merge
def _merge_defaults(specific, defaults):
    return {**defaults, **specific}

merged = _merge_defaults(pcfg.get("chat", {}), defaults)
print(f"Merged config: {merged}")
print(f"Final max_tokens: {merged.get('max_tokens', 4096)}")

# Now actually call get_chat_model with debug
print("\n--- Calling get_chat_model ---")
from llm_factory import get_chat_model
llm = get_chat_model()
print(f"LLM created: {llm}")
print(f"LLM model: {llm.model_name}")
print(f"LLM max_tokens: {llm.max_tokens}")
