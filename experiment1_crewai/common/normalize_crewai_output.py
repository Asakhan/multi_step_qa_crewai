"""normalize_crewai_output.py — CrewAI 출력의 누락된 '%' 단위를 **근거가 있을 때만** 복원.

배경: CrewAI 는 비율·증감률 답을 reasoning_trace 의 calculation 에서 (a/b)*100 으로
'퍼센트를 의도'해 계산했지만, final_answer 에는 단위 없이 bare 숫자(예: 15.65265)만
남겼다. 이 때문에 표기기반 채점기(metrics_compat.is_correct)가 비율 gold(0.15653)와
매칭하지 못했다. 채점기를 완화하지 않고, 누락된 '%' 만 근거 한정으로 복원한다.

규칙:
  - calculation 문자열에 **명시적 ×100 연산**('*100','* 100','×100', '...*100' 등)이
    있으면 그 답은 퍼센트 의도로 보고 final_answer 에 '%' 를 붙인다 → restore_reason='calc_x100'.
  - 근거가 없으면 final_answer 를 그대로 둔다 → restore_reason='none'.
  - '%' 부착 외 어떤 수치 변형도 금지. 부호/자릿수 절대 변경 금지.
  - 텍스트형(gold_answer_unit ∈ {항목명,사업부문명})은 정규화 대상 아님(그대로, 'none').
  - 이미 '%' 가 붙어있거나 다른 단위가 붙은(bare 숫자가 아닌) 답은 복원하지 않음('none').
"""
from __future__ import annotations

import re

from .metrics_compat import TEXT_UNITS

# 명시적 ×100(백분율 환산) 연산만 인정. *1000/*10000 등은 제외(뒤 자릿수 lookahead).
_X100 = re.compile(r"(?:[*×]\s*100(?![\d.])|(?<![\d.])100\s*[*×])")
# bare 숫자(부호·천단위구분기호·소수점만) — 이미 단위가 붙은 답은 복원 대상 아님.
_PURE_NUMBER = re.compile(r"^[-+]?[\d,]*\.?\d+$")

# reasoning_trace 안의 "calculation": "..." (또는 null) 추출.
_CALC = re.compile(r'"calculation"\s*:\s*("(?:[^"\\]|\\.)*"|null)')


def _final_calculation(trace: str) -> str | None:
    """trace 의 마지막(=final_answer 에 대응하는) 비-null calculation 문자열."""
    last = None
    for m in _CALC.finditer(trace or ""):
        raw = m.group(1)
        if raw == "null":
            continue
        try:
            last = raw[1:-1].encode().decode("unicode_escape")  # 따옴표 제거 + 이스케이프 해제
        except Exception:  # noqa: BLE001
            last = raw[1:-1]
    return last


def has_percent_calculation(trace: str) -> bool:
    calc = _final_calculation(trace)
    return bool(calc and _X100.search(calc))


def normalize_run(run: dict) -> tuple[str, str]:
    """run 한 건을 받아 (answer_text, restore_reason) 반환.

    answer_text 는 채점에 넘길 (필요시 '%' 복원된) 최종 답. 원본 run 은 변경하지 않는다.
    """
    final = run.get("final_answer")
    unit = run.get("gold_answer_unit")

    # 텍스트형은 정규화 대상 아님
    if unit in TEXT_UNITS:
        return (final if final is not None else "", "none")

    s = "" if final is None else str(final).strip()
    if s == "":
        return (s, "none")
    # 이미 '%' 표기가 있거나 bare 숫자가 아니면(다른 단위 부착) 복원하지 않음
    if "%" in s or not _PURE_NUMBER.match(s):
        return (s, "none")

    if has_percent_calculation(run.get("reasoning_trace", "")):
        return (s + "%", "calc_x100")
    return (s, "none")
