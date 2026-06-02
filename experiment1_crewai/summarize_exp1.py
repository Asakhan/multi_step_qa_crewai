"""summarize_exp1.py — results_exp1(.jsonl) 집계.

종속변수(논문 §0):
  - TSR(Task Success Rate)   = 성공수 / 전체 run
  - Token(입력/출력 분리)     = usage_metrics 합 + tiktoken 교차검증 합
  - Cost                     = pricing 기반 USD 합/평균
  - TPS(Tokens per Success)  = 총토큰 / 성공수
  - 기권율(Abstention rate)   = 기권수 / 전체 run

dataset(kdart|finqa) · task_type(T1~T5) 분해 포함.

사용:
  python summarize_exp1.py                                   # 원본 집계(stdout)
  python summarize_exp1.py results/results_exp1_rescored.jsonl --out results/summary_exp1_rescored.txt
  SUMMARIZE_INPUT=... python summarize_exp1.py               # 환경변수로도 입력 지정
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent
DEFAULT_IN = ROOT / "results" / "results_exp1.jsonl"

_BUF: list[str] = []


def emit(line: str = "") -> None:
    _BUF.append(line)
    print(line)


def load(path: Path) -> list[dict]:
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
    emit(f"\n## {title}")
    if a.get("n", 0) == 0:
        emit("  (기록 없음)")
        return
    emit(f"  n={a['n']}  success={a['success']}  TSR={a['TSR']:.1%}")
    emit(f"  기권={a['abstention']} ({a['abstention_rate']:.1%})  오류={a['errors']}  "
         f"재풀이={a['retried']}  검토플래그={a['judge_flag']}")
    emit(f"  토큰(usage)  in={a['input_tokens']:,}  out={a['output_tokens']:,}  total={a['total_tokens']:,}")
    emit(f"  토큰(tiktoken) in={a['input_tokens_tiktoken']:,}  out={a['output_tokens_tiktoken']:,}")
    tps = a['TPS_tokens_per_success']
    emit(f"  TPS(총토큰/성공)={tps if tps is not None else 'N/A'}")
    emit(f"  비용 합=${a['cost_total_usd']:.5f}  문항당=${a['cost_per_run_usd']:.6f}  "
         f"평균지연={a['avg_latency_s']}s")


def _correction_header(rows: list[dict]) -> None:
    """재채점본이면(success_old 존재) 상단에 정정 표기 + 원본 대비 변화 한 줄."""
    if not any("success_old" in r for r in rows):
        return

    def _tsr(sub, key):
        n = len(sub)
        if n == 0:
            return None
        return sum(r.get(key, 0) for r in sub) / n

    fin = [r for r in rows if r.get("dataset") == "finqa"]
    kdart = [r for r in rows if r.get("dataset") == "kdart"]
    flagged = sum(1 for r in rows if r.get("judge_flag"))
    o_all, n_all = _tsr(rows, "success_old"), _tsr(rows, "success")
    o_fin, n_fin = _tsr(fin, "success_old"), _tsr(fin, "success")
    o_kd, n_kd = _tsr(kdart, "success_old"), _tsr(kdart, "success")

    emit("※ 재채점본 (표기기반 채점기 + 비율답 '%' 복원 + 유니코드 기호 정규화(U+2212 등) 적용)")
    parts = []
    if o_fin is not None:
        parts.append(f"FinQA TSR {o_fin:.1%}→{n_fin:.1%}")
    if o_kd is not None:
        parts.append(f"KDART {o_kd:.1%}→{n_kd:.1%}")
    if o_all is not None:
        parts.append(f"전체 {o_all:.1%}→{n_all:.1%}")
    emit("  변화(원본 대비): " + ", ".join(parts)
         + f" (채점기 완화 없음; ×100 근거 비율답에만 '%' 복원, 유니코드 기호→ASCII 정규화). "
         + f"수기검토 {flagged}건.")
    # 직전 재채점본(v1) 대비 이번(v2)의 변화 — 유니코드 마이너스 처리 효과.
    kd_up = sum(1 for r in kdart if r.get("success_old") == 0 and r.get("success") == 1)
    if kd_up:
        emit(f"  직전 대비: 유니코드 마이너스(U+2212) 미처리로 오답이던 DART_T2_009 등 "
             f"KDART {kd_up} run 이 정답으로 전환.")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("input", nargs="?",
                    default=os.environ.get("SUMMARIZE_INPUT", str(DEFAULT_IN)),
                    help="집계할 results jsonl 경로")
    ap.add_argument("--out", default=None, help="요약 텍스트 저장 경로(미지정 시 stdout만)")
    args = ap.parse_args(argv)

    in_path = Path(args.input)
    rows = load(in_path)

    emit("=" * 70)
    emit(f"실험1 (CrewAI) 집계 — 총 {len(rows)} run  [입력: {in_path.name}]")
    emit("=" * 70)

    _correction_header(rows)

    _print_block("전체(Overall)", _agg(rows))

    by_ds = defaultdict(list)
    for r in rows:
        by_ds[r.get("dataset")].append(r)
    for ds in sorted(by_ds, key=lambda x: str(x)):
        _print_block(f"dataset = {ds}", _agg(by_ds[ds]))

    by_tt = defaultdict(list)
    for r in rows:
        by_tt[r.get("task_type")].append(r)
    emit("\n" + "-" * 70)
    emit("task_type 분해")
    for tt in sorted(by_tt, key=lambda x: str(x)):
        _print_block(f"task_type = {tt}", _agg(by_tt[tt]))

    emit("\n" + "=" * 70)

    if args.out:
        Path(args.out).write_text("\n".join(_BUF) + "\n", encoding="utf-8")
        print(f"\n[저장] {args.out}")


if __name__ == "__main__":
    main()
