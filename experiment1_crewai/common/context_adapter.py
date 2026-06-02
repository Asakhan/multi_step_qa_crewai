"""context_adapter.py — context_chunks 전체를 문항 문서 텍스트로 직렬화한다.
self-contained 통제의 핵심: 검색·임베딩·전역 인덱스 없이 문항에 동봉된
context_chunks 전체만 컨텍스트로 투입한다. 이 직렬화 결과는 LangGraph 실험과
반드시 동일해야 한다(프레임워크 간 입력 동치)."""
from __future__ import annotations


def serialize_context(context_chunks: list[dict]) -> str:
    """[{"chunk_id": str, "text": str}, ...] → 단일 문서 텍스트.
    chunk_id 헤더 + 본문을 순서대로 이어붙인다. 누락/공백은 건너뛴다."""
    parts = []
    for ch in context_chunks or []:
        cid = str(ch.get("chunk_id", "")).strip()
        text = str(ch.get("text", "")).strip()
        if not text:
            continue
        header = f"[{cid}]" if cid else "[chunk]"
        parts.append(f"{header}\n{text}")
    return "\n\n".join(parts)
