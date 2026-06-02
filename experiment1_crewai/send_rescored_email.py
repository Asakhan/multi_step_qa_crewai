"""send_rescored_email.py — 실험1(CrewAI) 재채점 정정 결과를 SMTP 로 재발송.

send_results_email.send() 를 재사용한다(.env 의 SMTP_* 자격증명). 본문 앞에 정정 사유를
붙이고 summary_exp1_rescored.txt 전체를 싣는다. 첨부는 재채점 CSV + 요약 txt.

SMTP 미설정이거나 SEND_EMAIL=0 이면 발송을 건너뛰고 콘솔에 안내한다(키 임의 입력 금지).
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

from send_results_email import send, MailConfigError

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
load_dotenv(ROOT / ".env")

SUBJECT = "[논문실험][재채점] 실험1 CrewAI 정정 — 비율답 단위복원 후 재채점"

REASON = (
    "── 정정 사유 ──\n"
    "1) 원인: CrewAI 가 비율·증감률 답을 reasoning_trace 의 calculation 에서 (a/b)*100 으로\n"
    "   '퍼센트를 의도'해 계산했으나, final_answer 에는 단위 없이 bare 숫자(예: 15.65265)만\n"
    "   남겨, 비율 gold(0.15653)와 매칭되지 않아 오답 처리되었습니다.\n"
    "2) 조치: 채점기 자체는 완화하지 않았습니다. calculation 에 명시적 ×100 근거가 있는\n"
    "   비율답에만 '%' 단위를 복원하고, LangGraph 와 동일한 표기기반 채점기로 재채점했습니다.\n"
    "3) 모델 재실행 없음: 보존된 출력(results_exp1.jsonl)을 재채점만 했습니다(원본 미변경).\n"
    "4) 단위 근거 없는 100배 차이·부호 불일치 등은 자동 정답 처리하지 않고 수기검토(judge_flag)\n"
    "   대상으로 남겼습니다(E1~E5 오류분류 후보).\n\n"
)


def main() -> int:
    if (os.environ.get("SEND_EMAIL") or "").strip() == "0":
        print("[건너뜀] SEND_EMAIL=0 → 발송하지 않음. 발송하려면 .env 에서 SEND_EMAIL 을 0 이외로 두세요.")
        return 0

    summary_path = RESULTS / "summary_exp1_rescored.txt"
    csv_path = RESULTS / "results_exp1_rescored.csv"
    if not summary_path.exists():
        print(f"[중단] {summary_path} 없음 — 먼저 summarize_exp1.py 로 재채점 요약을 생성하세요.")
        return 2

    summary = summary_path.read_text(encoding="utf-8")
    body = (
        "실험1 (CrewAI) 채점 정정본을 재발송합니다.\n\n"
        + REASON
        + "── 재채점 집계 요약 ──\n"
        + summary
        + "\n— msqa 자동 발송(SMTP) · 재채점본\n"
    )
    attachments = [csv_path, summary_path]

    try:
        sent = send(SUBJECT, body, attachments)
    except MailConfigError as e:
        print(f"[건너뜀/설정오류] {e}")
        print("  → .env 의 SMTP_USER / SMTP_PASSWORD 를 채우면 발송됩니다. (키/비밀번호는 임의로 채우지 않았습니다.)")
        return 2
    except Exception as e:  # noqa: BLE001
        print(f"[발송실패] {type(e).__name__}: {e}")
        return 1

    total = sum(p.stat().st_size for p in attachments if p.exists())
    print(f"[발송성공] → {', '.join(sent)} | 제목: {SUBJECT}")
    print(f"  첨부 {sum(p.exists() for p in attachments)}개, {total:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
