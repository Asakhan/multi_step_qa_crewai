"""scorer.py — 보정 채점기. 단위 정규화 + %↔소수 정합 + 상대오차 1% 허용.
수치형/텍스트형(항목명·사업부문명) 분기. 세 실험(CrewAI/LangGraph)에 동일 적용."""
from __future__ import annotations
import re
import unicodedata
from dataclasses import dataclass

# 유니코드 기호 정규화(U+2212 등) — 표기 차이로 인한 오판정 방지.
# NFKC 가 U+2212(−)/대시류를 ASCII '-' 로 바꾸지 않으므로 명시 치환을 NFKC 앞에 둔다.
_UNICODE_SYMBOL_MAP = {
    "−": "-", "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-",
    "％": "%", "，": ",", " ": " ",
}


def _ascii_symbols(t: str) -> str:
    """숫자 파싱 전 유니코드 기호를 ASCII 로 정규화(값·부호 불변, 과교정 아님).
    마이너스류→'-', 전각%→'%', 전각콤마→',', nbsp→' ', 전각숫자→반각(NFKC)."""
    for k, v in _UNICODE_SYMBOL_MAP.items():
        if k in t:
            t = t.replace(k, v)
    return unicodedata.normalize("NFKC", t)

# 허용오차 (논문 3장 judging 설정)
REL_TOL = 0.01      # 상대오차 < 1%
ABS_TOL = 0.01
INT_ABS_TOL = 0.5   # 정수형 정답
SMALL_THR = 0.001   # |gold| < 0.001 이면
SMALL_ABS = 0.001

TEXT_UNITS = {"항목명", "사업부문명"}
_MAGNITUDE_UNITS = [("조원", 1e12), ("억원", 1e8), ("백만원", 1e6), ("만원", 1e4), ("천원", 1e3), ("원", 1.0)]
_PLAIN_UNITS = ["%pt", "%p", "%", "배", "개", "명", "건", "회", "점", "pt", "x", "X"]


def normalize_number(s):
    if s is None:
        return None
    t = str(s).strip()
    if t == "":
        return None
    t = _ascii_symbols(t)   # 유니코드 기호 정규화(U+2212 등)
    t = t.replace(",", "").replace(" ", "").replace("₩", "").replace("$", "")
    t = re.sub(r"(?i)usd", "", t)
    scale = 1.0
    for unit, mult in _MAGNITUDE_UNITS:
        if t.endswith(unit):
            t = t[:-len(unit)]; scale = mult; break
    else:
        for unit in _PLAIN_UNITS:
            if t.endswith(unit):
                t = t[:-len(unit)]; break
    m = re.search(r"[-+]?\d*\.?\d+", t)
    if not m:
        return None
    try:
        return float(m.group()) * scale
    except ValueError:
        return None


def normalize_text(s) -> str:
    t = str(s or "").strip().lower()
    t = re.sub(r"[\(\（][^\)\）]*[\)\）]", "", t)   # 괄호 주석 제거
    t = re.sub(r"\s+", "", t)
    for ch in ["·", ",", ".", "'", '"', "’", "“", "”"]:
        t = t.replace(ch, "")
    return t


def numeric_close(gold: float, pred: float) -> bool:
    diff = abs(gold - pred)
    if abs(gold) < SMALL_THR:
        return diff <= SMALL_ABS
    if float(gold).is_integer() and diff <= INT_ABS_TOL:
        return True
    if diff <= ABS_TOL:
        return True
    if abs(gold) > 0 and diff / abs(gold) <= REL_TOL:
        return True
    return False


@dataclass
class Judgement:
    correct: bool
    judge_flag: bool   # 경계 케이스 — 저자 검토용
    mode: str          # 'numeric' | 'text'


def _text_judge(gold, pred) -> Judgement:
    g, p = normalize_text(gold), normalize_text(pred)
    if not g:
        return Judgement(False, True, "text")
    if g == p:
        return Judgement(True, False, "text")
    if g in p:
        return Judgement(True, True, "text")   # 포함 인정 + 검토 플래그
    return Judgement(False, False, "text")


def is_correct(gold, pred, unit: str | None = None) -> Judgement:
    """gold 와 pred 의 정답 일치 판정. unit 으로 텍스트/수치 분기."""
    force_text = (unit in TEXT_UNITS) if unit else False
    if not force_text:
        gn, pn = normalize_number(gold), normalize_number(pred)
        if gn is not None and pn is not None:
            ok = numeric_close(gn, pn)
            flag = (not ok and abs(gn) > 0 and abs(gn - pn) / abs(gn) <= 5 * REL_TOL)
            return Judgement(ok, flag, "numeric")
        if gn is not None and pn is None:
            tj = _text_judge(gold, pred)
            return Judgement(tj.correct, True, "numeric")
    return _text_judge(gold, pred)
