"""test_rescore.py — 단위복원 + 표기기반 채점기 회귀/과교정 방지 검증.

검증 범위:
  1) LangGraph strict 의미론 유지(bare 100배 보정 안 함, % 표기는 정합).
  2) 단위복원 효과(calculation 의 ×100 근거가 있을 때만 '%' 복원 → 정답).
  3) 과교정/부호/자릿수 금지.
  4) 텍스트형 유지.
  5) metrics_compat.is_correct 가 실제 LangGraph src/metrics.py 와 동일 판정인지 교차검증.

pytest 없이 `python common/test_rescore.py` 로 직접 실행 가능.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.metrics_compat import is_correct  # noqa: E402
from rescore_exp1 import score_run  # noqa: E402


def _nj(gold: str, final: str, calc: str | None = None, unit: str | None = None):
    """normalize+judge 헬퍼: 합성 run 을 만들어 score_run 으로 재채점한 결과."""
    trace = ""
    if calc is not None:
        trace = '```json\n{"final_answer": "%s", "calculation": "%s"}\n```' % (final, calc)
    run = {
        "gold_answer": gold, "final_answer": final, "gold_answer_unit": unit,
        "reasoning_trace": trace, "is_abstention": False, "success": 0,
    }
    r = score_run(run)
    return r["success"] == 1, bool(r["judge_flag"]), r["restore_reason"]


def run() -> None:
    # ── 1) LangGraph strict 회귀 유지 ──
    assert is_correct("0.14464", "14.464").correct is False      # bare 100배 보정 안 함
    assert is_correct("0.14464", "14.464%").correct is True       # %표기 있으면 정답

    # ── 2) 단위복원 효과 ──
    ok, _, reason = _nj("0.15653", "15.65265", calc="(849 / 5424) * 100")
    assert ok is True and reason == "calc_x100"

    # ── 3) ×100 근거 없음 → 복원X, 수기검토 ──
    ok, flag, reason = _nj("0.0585", "5.85036", calc="3.87*(1+0.51172)")
    assert ok is False and flag is True and reason == "none"

    # ── 4) 과교정/부호 금지 ──
    ok, _, _ = _nj("-0.12381", "12.38095", calc="(525 - 460) / 525 * 100")
    assert ok is False                                            # 부호 다름
    ok, _, _ = _nj("2.67175", "0.37429", calc="1246 / 3329 = 0.37429")
    assert ok is False                                            # 자릿수

    # 부호 같음 + ×100 → 정답
    ok, _, reason = _nj("-0.03438", "-3.4375", calc="((3.09 - 3.20) / 3.20) * 100 = -3.4375")
    assert ok is True and reason == "calc_x100"

    # ── 5) 텍스트형 유지 ──
    assert is_correct("영업이익", "영업이익", unit="항목명").correct is True

    # ── 6) 유니코드 기호 정규화(U+2212 등) ──
    # 유니코드 마이너스 = ASCII 마이너스 동치
    assert is_correct("−1.16%", "-1.16%").correct is True
    assert is_correct("−1.16%", "-1.16").correct is True       # 단위복원 결합 시에도 정답
    # 전각 하이픈-마이너스(U+FF0D) 정규화
    assert is_correct("－3.5", "-3.5").correct is True
    # 기존 가드 유지(깨지면 안 됨)
    assert is_correct("0.14464", "14.464").correct is False         # bare 100배 보정 안 함
    assert is_correct("-0.12381", "12.38095%").correct is False      # 부호 다름(− 정규화돼도 부호유지)
    # 단위복원 + 유니코드 결합(DART_T2_009 형: gold U+2212, calc ×100 으로 final '%' 복원)
    ok, _, _ = _nj("−1.16%", "-1.16", calc="((3.09 - 3.13) / 3.13) * 100 = -1.16", unit="%")
    assert ok is True

    print("[rescore] 단위복원·과교정방지·텍스트·유니코드 정규화 테스트 통과")

    _cross_check_langgraph()


def _cross_check_langgraph() -> None:
    """metrics_compat ↔ 실제 LangGraph src/metrics.py 가 동일 판정인지 확인."""
    lg = Path("/root/multi_step_qa_langgraph")
    if not (lg / "src" / "metrics.py").exists():
        print("[cross-check] LangGraph 미발견 — 교차검증 건너뜀")
        return
    sys.path.insert(0, str(lg))
    try:
        from src.metrics import is_correct as lg_is_correct  # type: ignore
    except Exception as e:  # noqa: BLE001
        print(f"[cross-check] LangGraph import 실패 — 건너뜀: {type(e).__name__}: {e}")
        return

    cases = [
        ("0.14464", "14.464", None), ("0.14464", "14.464%", None),
        ("0.15653", "15.65%", None), ("0.2895", "28.95%", None),
        ("-0.12381", "12.38%", None), ("0.1954", "16.35%", None),
        ("44.9", "44.9%", "%"), ("0.5", "50%", "%"), ("0.5", "50%", None),
        ("747", "74700", None), ("50%", "5000%", None),
        ("영업이익", "영업이익", "항목명"), ("철강 부문", "철강부문", "사업부문명"),
        ("94.0", "94", None), ("1234000000", "1,234백만원", None),
        # 유니코드 기호 정규화 동치 확인(양쪽 동일 판정이어야 함)
        ("−1.16%", "-1.16%", "%"), ("−1.16%", "-1.16", "%"),
        ("－3.5", "-3.5", None), ("−0.12381", "12.38095%", None),
    ]
    mismatches = []
    for g, p, u in cases:
        a = is_correct(g, p, u)
        b = lg_is_correct(g, p, u)
        if (a.correct, a.judge_flag, a.mode) != (b.correct, b.judge_flag, b.mode):
            mismatches.append((g, p, u, (a.correct, a.judge_flag, a.mode),
                               (b.correct, b.judge_flag, b.mode)))
    if mismatches:
        for m in mismatches:
            print("  MISMATCH:", m)
        raise AssertionError(f"metrics_compat ↔ LangGraph 판정 불일치 {len(mismatches)} 건")
    print(f"[cross-check] metrics_compat ↔ LangGraph 동일 판정 ({len(cases)} 케이스) ✓")


if __name__ == "__main__":
    run()
