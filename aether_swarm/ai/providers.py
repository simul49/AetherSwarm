"""
Multi-Provider LLM Orchestration with Intelligent Fallback
===========================================================
OpenAI-compatible API client supporting DeepSeek -> Qwen -> Hunyuan
with automatic failover, retry logic, and response caching.

Provider chain:
  1. DeepSeek (primary) - https://api.deepseek.com
  2. Qwen/DashScope (fallback 1) - https://dashscope.aliyuncs.com/compatible-mode/v1
  3. Hunyuan (fallback 2) - https://api.hunyuan.cloud.tencent.com/v1

Used for:
  - Semantic spatial memory reasoning
  - Natural language task parsing
  - Anomaly classification and description
  - Multi-modal sensor fusion interpretation
"""

import os
import time
import json
import logging
import threading
from typing import Optional, Dict, Any, List, Generator
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger(__name__)

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    logger.warning("openai package not installed. AI providers disabled. "
                   "Install with: pip install openai")

# Load .env if not already loaded
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


class ProviderStatus(Enum):
    ONLINE = "online"
    DEGRADED = "degraded"
    OFFLINE = "offline"
    RATE_LIMITED = "rate_limited"


@dataclass
class ProviderConfig:
    """Configuration for a single AI provider."""
    name: str
    api_key: str
    base_url: str
    model: str
    max_retries: int = 3
    timeout_s: float = 30.0
    priority: int = 0  # Lower = higher priority
    
    # Runtime state
    status: ProviderStatus = ProviderStatus.ONLINE
    consecutive_failures: int = 0
    last_error_time: float = 0.0
    total_requests: int = 0
    total_failures: int = 0


@dataclass
class AIResponse:
    """Standardized AI response across all providers."""
    content: str
    model: str
    provider: str
    latency_ms: float
    tokens_used: int = 0
    finish_reason: str = "stop"


class AIProvider:
    """
    Multi-provider AI orchestration with intelligent fallback.
    
    Features:
    - Automatic failover: DeepSeek -> Qwen -> Hunyuan
    - Circuit breaker: After 5 consecutive failures, skip provider for 30s
    - Response caching for identical prompts within 60s
    - Streaming support for long-form reasoning
    - Token usage tracking per provider
    
    Usage:
        provider = AIProvider()
        response = provider.chat("Analyze this swarm spatial data...")
        # Or with system prompt:
        response = provider.chat("What objects are in this scene?",
                                  system="You are a swarm robotics semantic analyzer.")
    """
    
    # Provider configuration
    PROVIDERS = [
        ("deepseek", {
            "api_key_env": "DEEPSEEK_API_KEY",
            "alt_key_env": "DEEPSEEK_ALT_API_KEY",
            "base_url": "https://api.deepseek.com",
            "model": "deepseek-chat",
            "priority": 0,
        }),
        ("qwen", {
            "api_key_env": "QWEN_API_KEY",
            "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "model": "qwen-plus",
            "priority": 1,
        }),
        ("hunyuan", {
            "api_key_env": "HUNYUAN_API_KEY",
            "base_url": "https://api.hunyuan.cloud.tencent.com/v1",
            "model": "hunyuan-lite",
            "priority": 2,
        }),
    ]
    
    # Circuit breaker settings
    CIRCUIT_BREAKER_THRESHOLD = 5       # Consecutive failures before breaking
    CIRCUIT_BREAKER_COOLDOWN_S = 30.0   # How long to skip provider
    
    # Simple in-memory cache
    _CACHE = {}
    _CACHE_TTL_S = 60.0
    _CACHE_MAX_SIZE = 256
    
    def __init__(self):
        self._providers: List[ProviderConfig] = []
        self._initialized = False
        self._lock = threading.Lock()
        self._cache: Dict[str, tuple] = {}
        self._total_requests = 0
        self._total_failures = 0
        
        self._init_providers()
    
    def _init_providers(self):
        """Initialize configured providers with API keys from environment."""
        if not OPENAI_AVAILABLE:
            logger.warning("[AI] openai package not available - AI features disabled")
            return
        
        for name, cfg in self.PROVIDERS:
            api_key = os.getenv(cfg["api_key_env"], "")
            
            # Try alt key for DeepSeek
            if not api_key and "alt_key_env" in cfg:
                api_key = os.getenv(cfg["alt_key_env"], "")
            
            if not api_key:
                logger.warning(f"[AI] No API key for {name}, skipping provider")
                continue
            
            base_url = os.getenv(f"{name.upper()}_BASE_URL", cfg["base_url"])
            model = os.getenv(f"AI_MODEL_{name.upper()}", cfg["model"])
            
            provider = ProviderConfig(
                name=name,
                api_key=api_key,
                base_url=base_url,
                model=model,
                priority=cfg["priority"],
                timeout_s=float(os.getenv("AI_REQUEST_TIMEOUT_S", "30")),
                max_retries=int(os.getenv("AI_MAX_RETRIES", "3")),
            )
            
            self._providers.append(provider)
            logger.info(f"[AI] Provider {name} registered: {model} @ {base_url}")
        
        # Sort by priority
        self._providers.sort(key=lambda p: p.priority)
        self._initialized = True
        
        if self._providers:
            logger.info(f"[AI] {len(self._providers)} providers ready: "
                       f"{' -> '.join(p.name for p in self._providers)}")
    
    @property
    def is_available(self) -> bool:
        """Check if at least one provider is online."""
        return any(p.status == ProviderStatus.ONLINE for p in self._providers)
    
    @property
    def online_providers(self) -> List[str]:
        """Get list of currently online providers."""
        return [p.name for p in self._providers if p.status == ProviderStatus.ONLINE]
    
    # ========================================================================
    # Main Chat Interface
    # ========================================================================
    
    def chat(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 1024,
        cache: bool = True,
    ) -> Optional[AIResponse]:
        """
        Send a chat completion through the provider chain.
        
        Args:
            prompt: User message content
            system: Optional system prompt
            temperature: 0.0 = deterministic, 1.0 = creative
            max_tokens: Maximum response tokens
            cache: Whether to use response caching
        
        Returns:
            AIResponse with content, or None if all providers failed.
        """
        if not self._providers:
            logger.error("[AI] No providers available")
            return None
        
        # Check cache
        cache_key = ""
        if cache:
            cache_key = self._cache_key(prompt, system, temperature)
            cached = self._check_cache(cache_key)
            if cached:
                return cached
        
        # Try each provider in priority order
        last_error = None
        for provider in self._providers:
            if not self._can_use_provider(provider):
                continue
            
            try:
                response = self._call_provider(provider, prompt, system, temperature, max_tokens)
                
                if response:
                    # Cache successful response
                    if cache and cache_key:
                        self._set_cache(cache_key, response)
                    
                    # Reset failure count on success
                    provider.consecutive_failures = 0
                    provider.status = ProviderStatus.ONLINE
                    
                    return response
                
            except Exception as e:
                last_error = e
                self._handle_provider_failure(provider, e)
                logger.warning(f"[AI] Provider {provider.name} failed: {e}")
        
        logger.error(f"[AI] All providers failed. Last error: {last_error}")
        self._total_failures += 1
        return None
    
    def chat_stream(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 1024,
    ) -> Generator[str, None, None]:
        """
        Stream chat completion chunks.
        
        Yields content fragments as they arrive.
        """
        if not self._providers:
            return
        
        for provider in self._providers:
            if not self._can_use_provider(provider):
                continue
            
            try:
                client = OpenAI(
                    api_key=provider.api_key,
                    base_url=provider.base_url + "/v1" if not provider.base_url.endswith("/v1") else provider.base_url,
                    timeout=provider.timeout_s,
                    max_retries=1,
                )
                
                stream = client.chat.completions.create(
                    model=provider.model,
                    messages=self._build_messages(prompt, system),
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=True,
                )
                
                for chunk in stream:
                    delta = chunk.choices[0].delta
                    if delta.content:
                        yield delta.content
                
                provider.consecutive_failures = 0
                provider.status = ProviderStatus.ONLINE
                return
                
            except Exception as e:
                self._handle_provider_failure(provider, e)
        
        # All providers failed
        yield ""
    
    # ========================================================================
    # Specialized Swarm Methods
    # ========================================================================
    
    def analyze_spatial_scene(
        self,
        objects: List[Dict],
        context: str = "",
    ) -> Optional[str]:
        """
        Analyze detected objects in a spatial scene and provide semantic reasoning.
        
        Args:
            objects: List of detected objects with labels, positions, confidence
            context: Additional mission context
        
        Returns:
            Natural language analysis of the scene.
        """
        if not objects:
            return "No objects detected in scene."
        
        obj_descriptions = []
        for obj in objects:
            label = obj.get("label", "unknown")
            confidence = obj.get("confidence", 0.0)
            pos = obj.get("position", {})
            obj_descriptions.append(
                f"- {label} (confidence: {confidence:.0%}) at ({pos.get('x',0)}, {pos.get('y',0)}, {pos.get('z',0)})"
            )
        
        prompt = f"""Analyze the following scene detected by a swarm robot:

Objects detected:
{chr(10).join(obj_descriptions)}

Mission context: {context or 'General swarm operation'}

Provide a concise analysis (2-4 sentences) covering:
1. What is the most significant finding?
2. Any safety or mission-critical observations?
3. Recommended next action for the swarm."""

        response = self.chat(
            prompt,
            system="You are an autonomous swarm robotics semantic analyzer. "
                   "Analyze spatial scenes detected by robot sensors. Be concise and action-oriented.",
            temperature=0.2,
            max_tokens=256,
        )
        
        return response.content if response else None
    
    def parse_task_description(
        self,
        natural_language: str,
    ) -> Optional[Dict]:
        """
        Parse a natural language task description into structured task parameters.
        
        Args:
            natural_language: Human description of desired swarm task
        
        Returns:
            Dict with task_type, target_position, capabilities, priority, or None.
        """
        prompt = f"""Parse the following natural language command into a structured swarm task:

Command: "{natural_language}"

Return ONLY valid JSON with these fields:
{{
    "task_type": "area_search|structural_inspection|perimeter_patrol|crop_dosing|line_inspection|formation_hold",
    "priority": 1-10 (10=critical),
    "target_position": {{"x": float, "y": float, "z": float}},
    "required_capabilities": ["capability1", ...],
    "estimated_duration_s": float
}}"""

        response = self.chat(
            prompt,
            system="You are a swarm command parser. Output only valid JSON.",
            temperature=0.0,
            max_tokens=512,
        )
        
        if response:
            try:
                # Extract JSON from response
                content = response.content.strip()
                if "```json" in content:
                    content = content.split("```json")[1].split("```")[0]
                elif "```" in content:
                    content = content.split("```")[1].split("```")[0]
                return json.loads(content)
            except json.JSONDecodeError:
                logger.warning(f"[AI] Failed to parse task JSON: {response.content[:100]}")
        
        return None
    
    def classify_anomaly(
        self,
        sensor_data: Dict[str, Any],
    ) -> Optional[str]:
        """
        Classify sensor anomaly with explanation.
        
        Args:
            sensor_data: Dict of sensor readings that triggered anomaly detection
        
        Returns:
            Classification string with confidence and explanation.
        """
        sensor_str = json.dumps(sensor_data, indent=2)
        
        prompt = f"""Classify this swarm robot sensor anomaly:

Sensor readings:
{sensor_str}

Return ONLY a JSON object:
{{
    "classification": "structural_crack|pipe_corrosion|thermal_anomaly|obstacle|false_positive|unknown",
    "confidence": 0.0-1.0,
    "severity": 1-10,
    "explanation": "one sentence",
    "recommended_action": "one sentence"
}}"""

        response = self.chat(
            prompt,
            system="You are an industrial inspection AI. Classify sensor anomalies precisely.",
            temperature=0.0,
            max_tokens=256,
        )
        
        if response:
            try:
                content = response.content.strip()
                if "```json" in content:
                    content = content.split("```json")[1].split("```")[0]
                return json.loads(content)
            except json.JSONDecodeError:
                return {"classification": "unknown", "explanation": response.content}
        
        return None
    
    # ========================================================================
    # Internal Methods
    # ========================================================================
    
    def _call_provider(
        self,
        provider: ProviderConfig,
        prompt: str,
        system: Optional[str],
        temperature: float,
        max_tokens: int,
    ) -> Optional[AIResponse]:
        """Make the actual API call to a provider."""
        start_time = time.time()
        
        # Ensure base_url ends with /v1 for OpenAI client
        base_url = provider.base_url
        if not base_url.endswith("/v1"):
            base_url = base_url.rstrip("/") + "/v1"
        
        client = OpenAI(
            api_key=provider.api_key,
            base_url=base_url,
            timeout=provider.timeout_s,
            max_retries=provider.max_retries,
        )
        
        messages = self._build_messages(prompt, system)
        
        completion = client.chat.completions.create(
            model=provider.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        
        latency_ms = (time.time() - start_time) * 1000
        choice = completion.choices[0]
        
        provider.total_requests += 1
        self._total_requests += 1
        
        return AIResponse(
            content=choice.message.content or "",
            model=completion.model,
            provider=provider.name,
            latency_ms=round(latency_ms, 1),
            tokens_used=completion.usage.total_tokens if completion.usage else 0,
            finish_reason=choice.finish_reason or "stop",
        )
    
    def _build_messages(self, prompt: str, system: Optional[str]) -> List[Dict]:
        """Build message list for API call."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return messages
    
    def _can_use_provider(self, provider: ProviderConfig) -> bool:
        """Check if a provider can be used (circuit breaker)."""
        with self._lock:
            if provider.status == ProviderStatus.OFFLINE:
                if provider.last_error_time > 0:
                    elapsed = time.time() - provider.last_error_time
                    if elapsed > self.CIRCUIT_BREAKER_COOLDOWN_S:
                        # Try again after cooldown
                        provider.status = ProviderStatus.DEGRADED
                        logger.info(f"[AI] Re-enabling provider {provider.name} after cooldown")
                        return True
                return False
            return True
    
    def _handle_provider_failure(self, provider: ProviderConfig, error: Exception):
        """Handle a provider failure with circuit breaker logic."""
        with self._lock:
            provider.consecutive_failures += 1
            provider.total_failures += 1
            provider.last_error_time = time.time()
            
            error_str = str(error)
            if "rate" in error_str.lower() or "429" in error_str:
                provider.status = ProviderStatus.RATE_LIMITED
            elif provider.consecutive_failures >= self.CIRCUIT_BREAKER_THRESHOLD:
                provider.status = ProviderStatus.OFFLINE
                logger.error(
                    f"[AI] Provider {provider.name} circuit breaker OPEN "
                    f"after {provider.consecutive_failures} consecutive failures"
                )
            else:
                provider.status = ProviderStatus.DEGRADED
    
    def _cache_key(self, prompt: str, system: Optional[str], temperature: float) -> str:
        """Generate a cache key for a request."""
        import hashlib
        raw = f"{system or ''}|{prompt}|{temperature}"
        return hashlib.md5(raw.encode()).hexdigest()
    
    def _check_cache(self, key: str) -> Optional[AIResponse]:
        """Check if a response is in the cache."""
        with self._lock:
            if key in self._cache:
                entry, timestamp = self._cache[key]
                if time.time() - timestamp < self._CACHE_TTL_S:
                    return entry
                else:
                    del self._cache[key]
        return None
    
    def _set_cache(self, key: str, response: AIResponse):
        """Store a response in the cache."""
        with self._lock:
            # Evict oldest if cache is full
            if len(self._cache) >= self._CACHE_MAX_SIZE:
                oldest_key = min(self._cache, key=lambda k: self._cache[k][1])
                del self._cache[oldest_key]
            self._cache[key] = (response, time.time())
    
    def get_stats(self) -> dict:
        """Get provider statistics."""
        return {
            "total_requests": self._total_requests,
            "total_failures": self._total_failures,
            "providers": [
                {
                    "name": p.name,
                    "model": p.model,
                    "status": p.status.value,
                    "requests": p.total_requests,
                    "failures": p.total_failures,
                    "consecutive_failures": p.consecutive_failures,
                }
                for p in self._providers
            ],
            "cache_entries": len(self._cache),
            "online": [p.name for p in self._providers if p.status == ProviderStatus.ONLINE],
        }


# ============================================================================
# Singleton Access
# ============================================================================

_global_provider: Optional[AIProvider] = None
_provider_lock = threading.Lock()


def get_ai_provider() -> AIProvider:
    """Get or create the global AI provider singleton."""
    global _global_provider
    with _provider_lock:
        if _global_provider is None:
            _global_provider = AIProvider()
        return _global_provider
