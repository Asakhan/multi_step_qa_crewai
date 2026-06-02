"""token_meter.py — tiktoken(cl100k_base) 기반 토큰 추정. 프레임워크 usage_metrics 와
교차검증값으로 병기한다 (논문 3.2.1 — CrewAI 토큰 누적 과대측정 통제)."""
from __future__ import annotations
import tiktoken

_ENC = tiktoken.get_encoding("cl100k_base")

def count_tokens(text: str) -> int:
    return len(_ENC.encode(text or ""))

def estimate_io(prompt_texts: list[str], completion_texts: list[str]) -> tuple[int, int]:
    """문항 1회 해결에 들어간 모든 호출의 프롬프트/완성 텍스트를 모아 추정."""
    it = sum(count_tokens(t) for t in prompt_texts)
    ot = sum(count_tokens(t) for t in completion_texts)
    return it, ot
