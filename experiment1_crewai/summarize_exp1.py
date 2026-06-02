"""summarize_exp1.py — results_exp1.jsonl 집계.

종속변수(논문 §0):
  - TSR(Task Success Rate)   = 성공수 / 전체 run
  - Token(입력/출력 분리)     = usage_metrics 합 + tiktoken 교차검증 합
  - Cost                     = pricing 기반 USD 합/평균
  - TPS(Tokens per Success)  = 총토큰 / 성공수
  - 기권율(Abstention rate)   = 기권수 / 전체 run

dataset(kdart|finqa) · task_type(T1~T5) 분해 포함.
"""
from __future__ import annotations
import json
from pathlib import Path
from collections import defaultdict

OUT = Path(__file__).resolve().parent / "results" / "results_exp1.jsonl"


def load(path: Path = OUT) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"[없음] {path} — 먼저 실험을 실행하세요.")
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _agg(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    succ = sum(r.get("success", 0) for r in rows)
    abst = sum(1 for r in rows if r.get("is_abstention"))
    err = sum(1 for r in rows if r.get("error_message"))
    retried = sum(1 for r in rows if r.get("retried"))
    flagged = sum(1 for r in rows if r.get("judge_flag"))
    in_tok = sum(r.get("input_tokens", 0) for r in rows)
    out_tok = sum(r.get("output_tokens", 0) for r in rows)
    tot_tok = sum(r.get("total_tokens", 0) for r in rows)
    in_tk = sum(r.get("input_tokens_tiktoken", 0) for r in rows)
    out_tk = sum(r.get("output_tokens_tiktoken", 0) for r in rows)
    cost = sum(r.get("cost", 0.0) for r in rows)
    lat = sum(r.get("latency", 0.0) for r in rows)
    return {
        "n": n,
        "success": succ,
        "TSR": round(succ / n, 4),
        "abstention": abst,
        "abstention_rate": round(abst / n, 4),
        "errors": err,
        "retried": retried,
        "judge_flag": flagged,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "total_tokens": tot_tok,
        "input_tokens_tiktoken": in_tk,
        "output_tokens_tiktoken": out_tk,
        "TPS_tokens_per_success": round(tot_tok / succ, 1) if succ else None,
        "cost_total_usd": round(cost, 6),
        "cost_per_run_usd": round(cost / n, 6),
        "avg_latency_s": round(lat / n, 2),
    }


def _print_block(title: str, a: dict):
    print(f"\n## {title}")
    if a.get("n", 0) == 0:
        print("  (기록 없음)")
        return
    print(f"  n={a['n']}  success={a['success']}  TSR={a['TSR']:.1%}")
    print(f"  기권={a['abstention']} ({a['abstention_rate']:.1%})  오류={a['errors']}  "
          f"재풀이={a['retried']}  검토플래그={a['judge_flag']}")
    print(f"  토큰(usage)  in={a['input_tokens']:,}  out={a['output_tokens']:,}  total={a['total_tokens']:,}")
    print(f"  토큰(tiktoken) in={a['input_tokens_tiktoken']:,}  out={a['output_tokens_tiktoken']:,}")
    tps = a['TPS_tokens_per_success']
    print(f"  TPS(총토큰/성공)={tps if tps is not None else 'N/A'}")
    print(f"  비용 합=${a['cost_total_usd']:.5f}  문항당=${a['cost_per_run_usd']:.6f}  "
          f"평균지연={a['avg_latency_s']}s")


def main():
    rows = load()
    print("=" * 70)
    print(f"실험1 (CrewAI) 집계 — 총 {len(rows)} run")
    print("=" * 70)

    _print_block("전체(Overall)", _agg(rows))

    by_ds = defaultdict(list)
    for r in rows:
        by_ds[r.get("dataset")].append(r)
    for ds in sorted(by_ds, key=lambda x: str(x)):
        _print_block(f"dataset = {ds}", _agg(by_ds[ds]))

    by_tt = defaultdict(list)
    for r in rows:
        by_tt[r.get("task_type")].append(r)
    print("\n" + "-" * 70)
    print("task_type 분해")
    for tt in sorted(by_tt, key=lambda x: str(x)):
        _print_block(f"task_type = {tt}", _agg(by_tt[tt]))

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
