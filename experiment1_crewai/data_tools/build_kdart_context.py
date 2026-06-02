"""build_kdart_context.py — kdart QA 를 self-contained FinQA-flat 스키마로 재생성.

문제: 기존 kdart_finqa.jsonl 의 context_chunks 는 evidence 청크 하나만 담아
표의 헤더 행(연도/기수)이 잘려 self-contained 가 깨졌다(예: '100|75|133' 의 연도 불명).

해결: 원본 청크(data/chunks/회사_연도.jsonl)에서 evidence 청크의 **섹션 내 ±W 윈도우**
를 모아 context_chunks 로 직렬화한다. 이러면 표 헤더가 값 행과 함께 들어와 복구된다.

출력 스키마(논문 §1, finqa.jsonl 과 동일 + kdart 부가 필드):
  id, question, gold_answer, gold_answer_unit, task_type, evidence_chunks,
  context_chunks:[{chunk_id,text}],
  (kdart 부가) task_type_design, reasoning_hops, evidence_quotes,
               source_company, source_report, source_section, filename

⚠️ 이 context 는 LangGraph 실험과 동일해야 한다(프레임워크 간 입력 동치).

사용:
  python data_tools/build_kdart_context.py \
      --qa /root/kdart_qa/data/final/kdart_qa_finqa_format.json \
      --chunks-dir /root/kdart_qa/data/chunks \
      --out data/kdart_finqa.jsonl --window 3
"""
from __future__ import annotations
import argparse
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

_IDX = re.compile(r"_(\d+)$")


def _idx(cid: str) -> int:
    m = _IDX.search(cid)
    return int(m.group(1)) if m else 0


def _prefix(cid: str) -> str:
    return _IDX.sub("", cid)


def load_chunks(chunks_dir: str):
    """모든 청크를 id→레코드, 섹션prefix→정렬된 id목록 으로 인덱싱."""
    chunks: dict[str, dict] = {}
    by_prefix: dict[str, list[str]] = defaultdict(list)
    for fp in glob.glob(str(Path(chunks_dir) / "*.jsonl")):
        with open(fp, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                cid = r["chunk_id"]
                chunks[cid] = r
                by_prefix[_prefix(cid)].append(cid)
    for p in by_prefix:
        by_prefix[p].sort(key=_idx)
    return chunks, by_prefix


def window_context(evidence_chunks, chunks, by_prefix, window: int) -> list[dict]:
    """evidence 청크들의 섹션 내 ±window 청크를 모아 [{chunk_id,text}] 로 반환.
    섹션·인덱스 순으로 정렬, 중복 제거."""
    selected: list[str] = []
    for ev in evidence_chunks:
        pre = _prefix(ev)
        ci = _idx(ev)
        for cid in by_prefix.get(pre, []):
            if abs(_idx(cid) - ci) <= window and cid not in selected:
                selected.append(cid)
    selected.sort(key=lambda x: (_prefix(x), _idx(x)))
    return [{"chunk_id": cid, "text": chunks[cid]["text"]} for cid in selected]


def convert(qa_path: str, chunks_dir: str, out_path: str, window: int) -> dict:
    chunks, by_prefix = load_chunks(chunks_dir)
    qa_items = json.load(open(qa_path, encoding="utf-8"))

    out_lines, missing, sizes = [], [], []
    for item in qa_items:
        meta = item.get("kdart_meta", {})
        qa = item.get("qa", {})
        ev = meta.get("evidence_chunks", []) or []
        ctx = window_context(ev, chunks, by_prefix, window)
        if not ctx:
            missing.append(item.get("id"))
            continue
        sizes.append(sum(len(c["text"]) for c in ctx))
        # evidence_quotes: kdart_meta 우선, 없으면 qa.gold_inds 값
        ev_quotes = meta.get("evidence_quotes")
        if ev_quotes is None:
            gi = qa.get("gold_inds") or {}
            ev_quotes = list(gi.values()) if isinstance(gi, dict) else []
        rec = {
            "id": item["id"],
            "question": qa.get("question", ""),
            "gold_answer": str(qa.get("answer", "")),
            "gold_answer_unit": meta.get("gold_answer_unit"),
            "task_type": meta.get("task_type"),
            "evidence_chunks": ev,
            "context_chunks": ctx,
            # kdart 부가 필드
            "task_type_design": meta.get("task_type_design"),
            "reasoning_hops": meta.get("reasoning_hops"),
            "evidence_quotes": ev_quotes,
            "source_company": meta.get("source_company"),
            "source_report": meta.get("source_report"),
            "source_section": meta.get("source_section"),
            "filename": item.get("filename"),
        }
        out_lines.append(json.dumps(rec, ensure_ascii=False))

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines) + "\n")

    import statistics
    return {
        "written": len(out_lines),
        "missing": missing,
        "ctx_chars": (min(sizes), int(statistics.median(sizes)), max(sizes)) if sizes else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", required=True, help="kdart_qa_finqa_format.json (raw qa+kdart_meta)")
    ap.add_argument("--chunks-dir", required=True, help="원본 청크 디렉터리 (회사_연도.jsonl)")
    ap.add_argument("--out", required=True, help="출력 kdart_finqa.jsonl")
    ap.add_argument("--window", type=int, default=3, help="섹션 내 evidence ±window 청크")
    args = ap.parse_args()
    res = convert(args.qa, args.chunks_dir, args.out, args.window)
    print(f"[OK] {res['written']}문항 작성 → {args.out} (window=±{args.window})")
    print(f"  context 크기(min/중앙/max 자): {res['ctx_chars']}")
    if res["missing"]:
        print(f"  [경고] 컨텍스트 미해결: {res['missing']}")


if __name__ == "__main__":
    main()
