"""metrics_compat.py — LangGraph src/metrics.py 의 is_correct 판정을 그대로 복제한
표기기반(strict) 채점기. 세 실험(CrewAI/LangGraph)이 **동일 채점 의미론**을 공유하도록,
CrewAI 재채점의 단일 기준으로 이 모듈을 쓴다.

설계(LangGraph 와 동일, 완화 금지):
  - 수치형: 단위 정규화 후 상대오차 < 1%(절대오차·정수·극소값 특례 포함).
  - 비율 소수 ↔ 퍼센트(100배) 정합은 **한쪽에만 명시적 '%' 표기가 있을 때만**,
    그리고 **같은 부호**일 때만 인정한다(부호 보존). bare 숫자 100배는 보정하지 않는다.
  - gold_answer_unit ∈ {%,%p,%pt} 이면 gold 는 이미 퍼센트 크기 → ×100 오인 방지.
  - 부호만 다르고 크기 정합이면 자동 정답 금지, judge_flag 로만 표시.
  - 텍스트형(항목명/사업부문명): 공백·괄호주석·대소문자 정규화 후 일치/포함.

허용오차 값은 LangGraph config/experiment.yaml 의 judging 블록과 동일(하드코딩).
common/test_rescore.py 가 양쪽(이 모듈 ↔ LangGraph metrics.py)이 같은 판정을 내는지 보장.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# 유니코드 기호 정규화(U+2212 등) — 표기 차이로 인한 오판정 방지.
# NFKC 가 U+2212(−)/대시류를 ASCII '-' 로 바꾸지 않으므로 명시 치환을 NFKC 앞에 둔다.
_UNICODE_SYMBOL_MAP = {
    "−": "-", "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-",
    "％": "%", "，": ",", " ": " ",
}


def _ascii_symbols(t: str) -> str:
    """숫자 파싱 전 유니코드 기호를 ASCII 로 정규화(값·부호 불변, 과교정 아님)."""
    for k, v in _UNICODE_SYMBOL_MAP.items():
        if k in t:
            t = t.replace(k, v)
    return unicodedata.normalize("NFKC", t)

# 허용오차 — LangGraph config/experiment.yaml judging 와 정합
REL_TOL = 0.01      # 상대오차 < 1%
ABS_TOL = 0.01
INT_ABS_TOL = 0.5   # 정수형 정답
SMALL_THR = 0.001   # |gold| < 0.001 이면
SMALL_ABS = 0.001

TEXT_UNITS = {"항목명", "사업부문명"}

# gold_answer_unit 이 이 집합이면 gold 값이 이미 "퍼센트 크기"(비율 소수가 아님)임을 뜻한다.
PERCENT_UNITS = {"%", "%p", "%pt"}

_MAGNITUDE_UNITS = [
    ("조원", 1e12),
    ("억원", 1e8),
    ("백만원", 1e6),
    ("만원", 1e4),
    ("천원", 1e3),
    ("원", 1.0),
]
_PLAIN_UNITS = ["%pt", "%p", "%", "배", "개", "명", "건", "회", "점", "pt", "x", "X"]


def _normalize_number_ex(s) -> tuple[float | None, bool]:
    """문자열을 단위 정규화하여 (float|None, is_percent) 로 반환.

    is_percent 는 값이 **명시적 퍼센트 표기**('...%')였는지 여부. '%pt'/'%p'(퍼센트
    포인트)는 차이값이라 비율 환산 대상이 아니므로 is_percent=False 로 둔다.
    """
    if s is None:
        return None, False
    t = str(s).strip()
    if t == "":
        return None, False
    t = _ascii_symbols(t)   # 유니코드 기호 정규화(U+2212 등)
    t = t.replace(",", "").replace(" ", "")
    t = t.replace("₩", "").replace("$", "")
    t = re.sub(r"(?i)usd", "", t)

    scale = 1.0
    is_percent = False
    for unit, mult in _MAGNITUDE_UNITS:
        if t.endswith(unit):
            t = t[: -len(unit)]
            scale = mult
            break
    else:
        for unit in _PLAIN_UNITS:
            if t.endswith(unit):
                t = t[: -len(unit)]
                if unit == "%":           # 순수 퍼센트만(%pt/%p 제외)
                    is_percent = True
                break

    m = re.search(r"[-+]?\d*\.?\d+", t)
    if not m:
        return None, False
    try:
        return float(m.group()) * scale, is_percent
    except ValueError:
        return None, False


def normalize_number(s) -> float | None:
    return _normalize_number_ex(s)[0]


def normalize_text(s) -> str:
    """공백·괄호주석·대소문자·구분점 정규화."""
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


def _percent_reconcile(gn: float, g_pct: bool, pn: float, p_pct: bool) -> bool:
    """비율 소수 ↔ 퍼센트 표기의 100배 스케일 정합 여부(같은 부호 한정).

    **정확히 한쪽만** 퍼센트('%')이고 다른 쪽이 비율 소수(|x|<=1)일 때에만 ×100 하여
    비교한다. 양쪽 다 퍼센트이거나 양쪽 다 비표기면 스케일하지 않아 무분별 보정을 막는다.
    부호가 다르면 numeric_close 가 실패하므로 여기서 정답 처리되지 않는다.
    """
    if g_pct == p_pct:
        return False
    if p_pct and not g_pct and abs(gn) <= 1.0 + 1e-9:
        return numeric_close(gn * 100.0, pn)
    if g_pct and not p_pct and abs(pn) <= 1.0 + 1e-9:
        return numeric_close(gn, pn * 100.0)
    return False


def _sign_only_mismatch(gn: float, g_pct: bool, pn: float, p_pct: bool) -> bool:
    """부호만 다르고 크기는 정합(필요시 퍼센트 100배 보정 후)하는가.

    True 면 '감소/증가' 부호 누락 의심 → 자동 정답 처리하지 않고 judge_flag 로만 남긴다.
    """
    if (gn < 0) == (pn < 0):
        return False
    ag, ap = abs(gn), abs(pn)
    if numeric_close(ag, ap):
        return True
    if g_pct != p_pct:
        if p_pct and not g_pct and ag <= 1.0 + 1e-9 and numeric_close(ag * 100.0, ap):
            return True
        if g_pct and not p_pct and ap <= 1.0 + 1e-9 and numeric_close(ag, ap * 100.0):
            return True
    return False


def _text_judge(gold, pred) -> Judgement:
    g = normalize_text(gold)
    p = normalize_text(pred)
    if not g:
        return Judgement(False, True, "text")
    if g == p:
        return Judgement(True, False, "text")
    if g in p:
        return Judgement(True, True, "text")   # 포함 인정 + 검토 플래그
    return Judgement(False, False, "text")


def is_correct(gold, pred, unit: str | None = None) -> Judgement:
    """gold 와 pred 의 정답 일치 판정. unit 으로 텍스트/수치 분기.
    LangGraph src/metrics.py 의 is_correct 와 동일 판정(완화 금지)."""
    force_text = unit in TEXT_UNITS if unit else False

    if not force_text:
        gn, g_pct = _normalize_number_ex(gold)
        pn, p_pct = _normalize_number_ex(pred)
        # gold 단위가 퍼센트면 gold 는 이미 퍼센트 크기(비율 소수 아님) → ×100 오인 방지.
        if unit in PERCENT_UNITS:
            g_pct = True
        if gn is not None and pn is not None:
            ok = numeric_close(gn, pn)
            # 비율↔퍼센트 100배 스케일 정합(같은 부호, 명시적 % 한쪽 한정)
            if not ok and _percent_reconcile(gn, g_pct, pn, p_pct):
                ok = True
            flag = False
            if not ok:
                if _sign_only_mismatch(gn, g_pct, pn, p_pct):
                    flag = True
                elif abs(gn) > 0 and abs(gn - pn) / abs(gn) <= 5 * REL_TOL:
                    flag = True
            return Judgement(ok, flag, "numeric")
        if gn is not None and pn is None:
            tj = _text_judge(gold, pred)
            return Judgement(tj.correct, True, "numeric")

    return _text_judge(gold, pred)
