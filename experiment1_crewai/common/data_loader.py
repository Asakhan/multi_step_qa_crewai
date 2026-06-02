"""data_loader.py — kdart_finqa.jsonl(40) + finqa.jsonl(20) 로드 → 60문항 통합.
각 문항에 dataset 라벨(kdart|finqa) 부여. 스키마·문항수 검증 포함.
검색·임베딩·전역 인덱스 없이 self-contained 컨텍스트만 사용한다."""
from __future__ import annotations
import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
KDART_FILE = DATA_DIR / "kdart_finqa.jsonl"
FINQA_FILE = DATA_DIR / "finqa.jsonl"

REQUIRED_KEYS = ("id", "question", "gold_answer", "task_type", "context_chunks")

EXPECTED = {"kdart": 40, "finqa": 20}


class DatasetError(Exception):
    pass


def _load_jsonl(path: Path, dataset: str) -> list[dict]:
    if not path.exists():
        raise DatasetError(f"[누락] 데이터 파일이 없습니다: {path}")
    items, errs = [], []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception as e:
                errs.append(f"  - {path.name}:{ln} JSON 파싱 실패: {e}")
                continue
            missing = [k for k in REQUIRED_KEYS if k not in r]
            if missing:
                errs.append(f"  - {path.name}:{ln} (id={r.get('id')}) 필수 키 누락: {missing}")
                continue
            if not isinstance(r.get("context_chunks"), list) or not r["context_chunks"]:
                errs.append(f"  - {path.name}:{ln} (id={r.get('id')}) context_chunks 비어있음/형식오류")
                continue
            r["dataset"] = dataset
            items.append(r)
    if errs:
        raise DatasetError(f"[스키마 오류] {path.name}\n" + "\n".join(errs))
    return items


def load_all(strict: bool = True) -> list[dict]:
    """두 파일을 로드해 60문항 통합 리스트 반환. strict=True 면 문항수 검증."""
    kdart = _load_jsonl(KDART_FILE, "kdart")
    finqa = _load_jsonl(FINQA_FILE, "finqa")
    if strict:
        problems = []
        if len(kdart) != EXPECTED["kdart"]:
            problems.append(f"  - kdart_finqa.jsonl: {len(kdart)}문항 (기대 {EXPECTED['kdart']})")
        if len(finqa) != EXPECTED["finqa"]:
            problems.append(f"  - finqa.jsonl: {len(finqa)}문항 (기대 {EXPECTED['finqa']})")
        total = len(kdart) + len(finqa)
        if total != sum(EXPECTED.values()):
            problems.append(f"  - 합계: {total}문항 (기대 {sum(EXPECTED.values())})")
        if problems:
            raise DatasetError("[문항수 오류]\n" + "\n".join(problems))
    return kdart + finqa


def validate() -> dict:
    """존재·스키마·문항수 검증만 수행하고 요약 반환. 실패 시 DatasetError."""
    items = load_all(strict=True)
    by_ds, by_task = {}, {}
    for r in items:
        by_ds[r["dataset"]] = by_ds.get(r["dataset"], 0) + 1
        by_task[r["task_type"]] = by_task.get(r["task_type"], 0) + 1
    return {"total": len(items), "by_dataset": by_ds, "by_task_type": dict(sorted(by_task.items()))}


if __name__ == "__main__":
    try:
        summary = validate()
        print("[OK] 데이터 검증 통과")
        print(f"  총 {summary['total']}문항")
        print(f"  dataset: {summary['by_dataset']}")
        print(f"  task_type: {summary['by_task_type']}")
    except DatasetError as e:
        print("[FAIL] 데이터 검증 실패\n")
        print(e)
        raise SystemExit(1)
