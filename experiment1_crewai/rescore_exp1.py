"""rescore_exp1.py — 실험1(CrewAI) 결과를 **표기기반 채점기(metrics_compat)** 로 재채점.

원칙(사용자 지침):
  - 채점기를 완화하지 않는다. LangGraph metrics.py 와 동일한 strict 판정(metrics_compat)을 쓴다.
  - 진짜 원인은 CrewAI 출력의 누락된 '%' 단위 → calculation 에 ×100 근거가 있을 때만 복원.
  - LLM 재호출 없음(보존된 출력 재채점만). 원본 results_exp1.jsonl 절대 미변경.

각 run:
  - is_abstention==True → success=0 유지(기권 별도 집계, 재채점 대상 아님).
  - 그 외: normalize → judged = is_correct(gold, answer_text, unit)
           success = 1 if judged.correct else 0.
  - judge_flag: restore_reason=='none' 인데 수치상 gold 와 100배 근접(부호 동일)이면 True
                (단위 근거 없는 100배 → 수기검토). 그 외엔 judged.judge_flag.
  - 새 필드: success_old, final_answer_normalized, restore_reason.
  - 토큰/비용/지연/verify_result/retried 등은 그대로.

출력: results/results_exp1_rescored.jsonl, results/results_exp1_rescored.csv.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from common.metrics_compat import is_correct, normalize_number, numeric_close
from common.normalize_crewai_output import normalize_run

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "results" / "results_exp1.jsonl"
OUT_JSONL = ROOT / "results" / "results_exp1_rescored.jsonl"
OUT_CSV = ROOT / "results" / "results_exp1_rescored.csv"

CSV_FIELDS = [
    "run_id", "id", "dataset", "task_type", "run_index",
    "gold_answer", "gold_answer_unit", "final_answer", "final_answer_normalized",
    "restore_reason", "verify_result", "retried",
    "success_old", "success", "judge_flag", "is_abstention",
    "input_tokens", "output_tokens", "total_tokens",
    "input_tokens_tiktoken", "output_tokens_tiktoken",
    "cost", "latency", "timestamp", "error_message",
]


def _is_100x_near_same_sign(gn: float | None, pn: float | None) -> bool:
    """부호 동일 + (gold×100≈pred 또는 gold≈pred×100). 단위 근거 없는 100배 의심."""
    if gn is None or pn is None:
        return False
    if (gn < 0) != (pn < 0):
        return False
    return numeric_close(gn * 100.0, pn) or numeric_close(gn, pn * 100.0)


def score_run(run: dict) -> dict:
    """run 한 건 재채점 결과(원본 run 미변경). 새 run dict(복사본) 반환."""
    out = dict(run)
    out["success_old"] = run.get("success", 0)

    answer_text, restore_reason = normalize_run(run)
    out["final_answer_normalized"] = answer_text
    out["restore_reason"] = restore_reason

    if run.get("is_abstention"):
        # 기권은 재채점 대상 아님 — success=0 유지, judge_flag 도 유지.
        out["success"] = 0
        out["judge_flag"] = bool(run.get("judge_flag", False))
        return out

    judged = is_correct(run.get("gold_answer"), answer_text, run.get("gold_answer_unit"))
    out["success"] = 1 if judged.correct else 0

    flag = judged.judge_flag
    if not judged.correct and restore_reason == "none":
        gn = normalize_number(run.get("gold_answer"))
        pn = normalize_number(answer_text)
        if _is_100x_near_same_sign(gn, pn):
            flag = True   # 단위 근거 없는 100배 근접 → 수기검토
    out["judge_flag"] = bool(flag)
    return out


def main() -> int:
    if not SRC.exists():
        raise SystemExit(f"[없음] {SRC}")
    rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]

    # 직전 재채점본(있으면)의 success 를 run_id 로 보관 — 이번 수정의 추가 변화 추적용.
    prior: dict[str, int] = {}
    if OUT_JSONL.exists():
        for l in OUT_JSONL.read_text(encoding="utf-8").splitlines():
            if l.strip():
                pr = json.loads(l)
                prior[pr.get("run_id")] = pr.get("success")

    rescored = [score_run(r) for r in rows]

    # 원본은 절대 덮어쓰지 않는다. 새 파일로만 저장.
    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for r in rescored:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(OUT_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rescored:
            w.writerow(r)

    # ── 변경 요약 ──
    up = [r for r in rescored if r["success_old"] == 0 and r["success"] == 1]
    down = [r for r in rescored if r["success_old"] == 1 and r["success"] == 0]
    flagged = [r for r in rescored if r.get("judge_flag")]

    up_by_ds = defaultdict(int)
    for r in up:
        up_by_ds[r.get("dataset")] += 1

    print("=" * 70)
    print(f"재채점 완료 — 총 {len(rescored)} run | 출력: {OUT_JSONL.name}, {OUT_CSV.name}")
    print("=" * 70)

    # 이번 수정으로 직전 재채점본 대비 추가 전환된 run
    if prior:
        add_up = [r for r in rescored if prior.get(r["run_id"]) == 0 and r["success"] == 1]
        add_down = [r for r in rescored if prior.get(r["run_id"]) == 1 and r["success"] == 0]
        print(f"[직전 재채점본 대비] 추가 0→1 전환: {len(add_up)} 건")
        for r in add_up:
            print(f"    + [{r.get('dataset')}] {r['id']} | gold={r['gold_answer']} "
                  f"pred={r['final_answer']} restore={r['restore_reason']}")
        if add_down:
            print(f"  ⚠️  직전 대비 1→0 역전: {len(add_down)} 건")
            for r in add_down:
                print(f"    - [{r.get('dataset')}] {r['id']} | gold={r['gold_answer']} pred={r['final_answer']}")
        else:
            print("  직전 대비 1→0 역전: 0 건 (정상)")
        print("-" * 70)

    print(f"[원본(success_old) 대비] 0→1 전환: {len(up)} 건")
    for ds in sorted(up_by_ds):
        print(f"    {ds}: +{up_by_ds[ds]}")
    if down:
        print(f"⚠️  1→0 발생: {len(down)} 건 (정상이면 0이어야 함)")
        for r in down:
            print(f"    {r['id']} | gold={r['gold_answer']} pred={r['final_answer']}")
    else:
        print("1→0 발생: 0 건 (정상)")

    print(f"\n수기검토(judge_flag) 대상: {len(flagged)} 건")
    for r in flagged:
        print(f"    [{r.get('dataset')}] {r['id']} | gold={r['gold_answer']} "
              f"pred={r['final_answer']} restore={r['restore_reason']}")

    # 데이터셋별 success 변화(old→new)
    print("\n데이터셋별 success (old→new):")
    by_ds = defaultdict(lambda: [0, 0, 0])  # [n, old_succ, new_succ]
    for r in rescored:
        d = by_ds[r.get("dataset")]
        d[0] += 1
        d[1] += r["success_old"]
        d[2] += r["success"]
    for ds in sorted(by_ds):
        n, o, ns = by_ds[ds]
        print(f"    {ds}: {o}/{n} ({o/n:.1%}) → {ns}/{n} ({ns/n:.1%})")
    n = len(rescored)
    o = sum(r["success_old"] for r in rescored)
    ns = sum(r["success"] for r in rescored)
    print(f"    전체: {o}/{n} ({o/n:.1%}) → {ns}/{n} ({ns/n:.1%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
