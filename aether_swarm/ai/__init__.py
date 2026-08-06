"""
AetherSwarm AI Module
======================
Multi-provider LLM orchestration with fallback chain (DeepSeek -> Qwen -> Hunyuan)
and semantic reasoning engine for spatial memory understanding.
"""

from .providers import AIProvider, get_ai_provider
from .semantic_engine import SemanticEngine

__all__ = ["AIProvider", "get_ai_provider", "SemanticEngine"]
