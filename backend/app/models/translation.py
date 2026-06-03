from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import httpx

from ..config import settings

logger = logging.getLogger(__name__)

_RPM = settings.TRANSLATION_RPM
_EMOTION_MAP = {
    "high_energy": "shouting, aggressive, intense",
    "medium_high_energy": "excited, animated, urgent",
    "medium_energy": "conversational, neutral",
    "medium_low_energy": "calm, relaxed, thoughtful",
    "low_energy": "whispering, exhausted, barely audible",
}

_GROQ_BASE = "https://api.groq.com/openai/v1"
_OPENROUTER_BASE = "https://openrouter.ai/api/v1"


def _estimate_char_budget(duration_ms: int, tgt_lang: str = "en") -> int:
    wpm = {
        "en": 150, "es": 160, "fr": 160, "de": 140, "it": 160,
        "pt": 160, "ru": 120, "ja": 90, "ko": 90, "zh": 100,
    }.get(tgt_lang, 150)
    seconds = duration_ms / 1000.0
    return int(wpm * seconds / 60 * 5.5)


def _classify_emotion(energy: float, pitch_var: float) -> str:
    score = energy * 0.7 + min(pitch_var / 1000.0, 1.0) * 0.3
    if score > 0.8:
        return "high_energy"
    if score > 0.6:
        return "medium_high_energy"
    if score > 0.4:
        return "medium_energy"
    if score > 0.2:
        return "medium_low_energy"
    return "low_energy"


def _build_prompt(
    text: str,
    src_lang: str,
    tgt_lang: str,
    max_duration_ms: int,
    speaker: str,
    emotion_tag: str,
    emotion_desc: str,
) -> str:
    char_budget = _estimate_char_budget(max_duration_ms, tgt_lang)

    lines = [
        f"Translate this {src_lang} dialogue to {tgt_lang}.",
        f"Speaker: {speaker}",
        f"Delivery: {emotion_desc}",
        f"Strict constraints:",
        f"  - Output MUST be at most {char_budget} characters",
        f"  - Use conversational {tgt_lang} with natural idioms",
        f"  - Match the speaker's tone ({emotion_desc})",
        f"  - No explanations, no quotes, no labels",
        f"  - Respond with ONLY the translation",
        f"",
        f"Text: {text}",
    ]
    return "\n".join(lines)


@dataclass
class ProviderStats:
    name: str
    success_count: int = 0
    failure_count: int = 0
    total_latency_ms: float = 0.0
    last_error: str = ""


class TokenBucket:
    def __init__(self, rate: float, burst: int = 5):
        self._rate = rate
        self._burst = burst
        self._tokens = float(burst)
        self._last = time.monotonic()
        self._total_waited = 0.0

    async def acquire(self):
        now = time.monotonic()
        elapsed = now - self._last
        self._tokens = min(
            self._burst, self._tokens + elapsed * self._rate / 60.0
        )
        self._last = now
        if self._tokens < 1.0:
            wait = (1.0 - self._tokens) * 60.0 / self._rate
            jitter = wait * 0.1
            total_wait = wait + jitter
            await asyncio.sleep(total_wait)
            self._total_waited += total_wait
            self._tokens = 0.0
        else:
            self._tokens -= 1.0


class TranslationEngine:
    def __init__(self):
        self._bucket = TokenBucket(rate=_RPM, burst=5)
        self._src_lang: str = "auto"
        self._tgt_lang: str = "en"
        self._consecutive_failures: Dict[str, int] = {"groq": 0, "openrouter": 0}

        self._groq = httpx.AsyncClient(
            base_url=_GROQ_BASE,
            timeout=10.0,
            headers={"Authorization": f"Bearer {settings.GROQ_API_KEY}"},
        )
        self._openrouter = httpx.AsyncClient(
            base_url=_OPENROUTER_BASE,
            timeout=15.0,
            headers={
                "Authorization": f"Bearer {settings.OPENROUTER_API_KEY}",
                "HTTP-Referer": "https://github.com/cine-dub",
                "X-Title": "cine-dub",
            },
        )

        self.stats = {
            "groq": ProviderStats(name="Groq"),
            "openrouter": ProviderStats(name="OpenRouter"),
        }

    def set_languages(self, src: str, tgt: str):
        self._src_lang = src
        self._tgt_lang = tgt

    async def translate(
        self,
        text: str,
        max_duration_ms: int = 5000,
        speaker: str = "",
        energy: float = 0.5,
        pitch_variance: float = 0.0,
        timeout: float = 2.0,
    ) -> Optional[str]:
        if not text or not text.strip():
            return ""

        emotion_key = _classify_emotion(energy, pitch_variance)
        emotion_desc = _EMOTION_MAP.get(emotion_key, "conversational, neutral")

        prompt = _build_prompt(
            text=text,
            src_lang=self._src_lang,
            tgt_lang=self._tgt_lang,
            max_duration_ms=max_duration_ms,
            speaker=speaker,
            emotion_tag=emotion_key,
            emotion_desc=emotion_desc,
        )

        providers = []

        if settings.GROQ_API_KEY and self._consecutive_failures["groq"] < 3:
            providers.append(("groq", self._groq, settings.TRANSLATION_MODEL))
        if settings.OPENROUTER_API_KEY:
            providers.append(
                ("openrouter", self._openrouter, settings.TRANSLATION_FALLBACK_MODEL)
            )

        if not providers:
            logger.error("No translation providers configured")
            return None

        await self._bucket.acquire()

        for name, client, model in providers:
            try:
                t0 = time.monotonic()
                resp = await asyncio.wait_for(
                    client.post(
                        "/chat/completions",
                        json={
                            "model": model,
                            "messages": [
                                {
                                    "role": "system",
                                    "content": (
                                        "You are a professional dialogue translator. "
                                        "Translate the given text naturally while "
                                        "preserving tone, emotion, and timing. "
                                        "Output ONLY the translated text."
                                    ),
                                },
                                {"role": "user", "content": prompt},
                            ],
                            "max_tokens": 200,
                            "temperature": 0.3,
                            "top_p": 0.9,
                        },
                    ),
                    timeout=timeout,
                )
                latency = (time.monotonic() - t0) * 1000

                if resp.status_code == 429:
                    self._consecutive_failures[name] += 1
                    self.stats[name].failure_count += 1
                    logger.warning(
                        "%s rate limited (429), %d consecutive failures",
                        name, self._consecutive_failures[name],
                    )
                    if name == "groq":
                        retry_after = resp.headers.get("retry-after-ms", "1000")
                        try:
                            wait = int(retry_after) / 1000.0
                        except ValueError:
                            wait = 1.0
                        await asyncio.sleep(min(wait, 3.0))
                    continue

                resp.raise_for_status()
                self._consecutive_failures[name] = 0
                result = resp.json()
                content = (
                    result.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                    .strip()
                )

                self.stats[name].success_count += 1
                self.stats[name].total_latency_ms += latency

                if not content:
                    logger.warning("%s returned empty translation", name)
                    continue

                content = self._clean_output(content)

                if self._exceeds_budget(content, max_duration_ms):
                    logger.debug(
                        "Translation exceeds budget (%d chars), truncating",
                        len(content),
                    )
                    content = self._truncate_to_budget(content, max_duration_ms)

                logger.debug(
                    "Translation %s (%s, %.0fms): %r -> %r",
                    name, emotion_key, latency, text[:40], content[:40],
                )
                return content

            except httpx.TimeoutException:
                self._consecutive_failures[name] += 1
                self.stats[name].failure_count += 1
                logger.warning("%s timeout (%.1fs), fallback", name, timeout)
                continue

            except httpx.HTTPStatusError as e:
                self._consecutive_failures[name] += 1
                self.stats[name].failure_count += 1
                self.stats[name].last_error = f"HTTP {e.response.status_code}"
                if e.response.status_code == 401:
                    logger.error("%s auth error — check API key", name)
                    continue
                logger.warning("%s error %d, fallback", name, e.response.status_code)
                continue

            except Exception as e:
                self._consecutive_failures[name] += 1
                self.stats[name].failure_count += 1
                self.stats[name].last_error = str(e)[:60]
                if name == "groq":
                    logger.warning(f"{name} error: {{e}}, fallback", extra={"e": e})
                    continue
                logger.error(f"All providers failed, last: {{e}}", extra={"e": e})
                return None

        return None

    def _clean_output(self, text: str) -> str:
        text = re.sub(r'^["\']|["\']$', "", text)
        text = re.sub(r'^Translation[:\s]*', "", text, flags=re.IGNORECASE)
        text = re.sub(r'^Here\'s the translation[:\s]*', "", text, flags=re.IGNORECASE)
        return text.strip()

    def _exceeds_budget(self, text: str, duration_ms: int) -> bool:
        budget = _estimate_char_budget(duration_ms, self._tgt_lang)
        return len(text) > budget * 1.3

    def _truncate_to_budget(self, text: str, duration_ms: int) -> str:
        budget = _estimate_char_budget(duration_ms, self._tgt_lang)
        if len(text) <= budget:
            return text
        sentences = re.split(r"(?<=[.!?])\s+", text)
        truncated = ""
        for s in sentences:
            if len(truncated) + len(s) <= budget:
                truncated += s + " "
            else:
                break
        return truncated.strip() or text[:budget].rsplit(" ", 1)[0]

    async def close(self):
        await self._groq.aclose()
        await self._openrouter.aclose()
