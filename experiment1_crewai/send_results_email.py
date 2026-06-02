"""send_results_email.py — 실험1 결과를 SMTP 로 발송(첨부 지원).

multi_step_qa_langchain/msqa/mailer.py 설계를 참고:
표준 라이브러리 smtplib 만 사용하고, 자격증명은 .env 에서 읽는다(MCP 비의존).
mailer.py 는 첨부를 지원하지 않으므로 EmailMessage.add_attachment 로 확장했다.

환경변수(.env): SMTP_HOST(기본 smtp.gmail.com), SMTP_PORT(587=STARTTLS, 465=SSL),
SMTP_USER, SMTP_PASSWORD, MAIL_FROM(기본 SMTP_USER), MAIL_TO(기본 thomas@itengineers.net).

사용:
  python send_results_email.py            # results/ 산출물을 기본 수신자에게 발송
  python send_results_email.py --to a@b.com
"""
from __future__ import annotations

import argparse
import mimetypes
import os
import smtplib
import ssl
from email.message import EmailMessage
from email.utils import formatdate, make_msgid
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DEFAULT_TO = "thomas@itengineers.net"

# SMTP 자격증명은 이 프로젝트의 .env 에서만 읽는다.
load_dotenv(ROOT / ".env")


class MailConfigError(RuntimeError):
    pass


def _cfg() -> dict:
    host = os.environ.get("SMTP_HOST", "smtp.gmail.com").strip()
    port = int((os.environ.get("SMTP_PORT") or "587").strip())
    user = (os.environ.get("SMTP_USER") or "").strip()
    password = (os.environ.get("SMTP_PASSWORD") or "").strip()
    mail_from = (os.environ.get("MAIL_FROM") or user).strip()
    mail_to = (os.environ.get("MAIL_TO") or DEFAULT_TO).strip()
    missing = [k for k, v in (("SMTP_USER", user), ("SMTP_PASSWORD", password)) if not v]
    if missing:
        raise MailConfigError(f"SMTP 자격증명 누락: {', '.join(missing)} (.env 확인)")
    return {"host": host, "port": port, "user": user, "password": password,
            "from": mail_from or user, "to": mail_to}


def _attach(msg: EmailMessage, path: Path) -> None:
    ctype, _ = mimetypes.guess_type(str(path))
    maintype, subtype = (ctype.split("/", 1) if ctype else ("application", "octet-stream"))
    msg.add_attachment(path.read_bytes(), maintype=maintype, subtype=subtype,
                       filename=path.name)


def send(subject: str, body: str, attachments: list[Path], to: str | None = None,
         timeout: float = 60.0) -> list[str]:
    cfg = _cfg()
    recipients = [r.strip() for r in (to or cfg["to"]).split(",") if r.strip()]
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = cfg["from"]
    msg["To"] = ", ".join(recipients)
    msg["Date"] = formatdate(localtime=True)
    msg["Message-ID"] = make_msgid(domain="msqa.local")
    msg.set_content(body)
    for p in attachments:
        if p.exists():
            _attach(msg, p)

    context = ssl.create_default_context()
    if cfg["port"] == 465:
        with smtplib.SMTP_SSL(cfg["host"], cfg["port"], timeout=timeout, context=context) as s:
            s.login(cfg["user"], cfg["password"])
            s.send_message(msg, from_addr=cfg["from"], to_addrs=recipients)
    else:
        with smtplib.SMTP(cfg["host"], cfg["port"], timeout=timeout) as s:
            s.ehlo(); s.starttls(context=context); s.ehlo()
            s.login(cfg["user"], cfg["password"])
            s.send_message(msg, from_addr=cfg["from"], to_addrs=recipients)
    return recipients


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--to", default=None)
    args = ap.parse_args()

    summary_path = RESULTS / "summary_exp1.txt"
    body = summary_path.read_text(encoding="utf-8") if summary_path.exists() else "(요약 없음)"
    body = (
        "실험1 (CrewAI 역할기반 위임: 근거추출→풀이→검증, 검증 항상·FAIL 1회 재풀이) "
        "180-run 결과를 첨부합니다.\n"
        "기반 LLM: gemini-2.5-flash, temperature=0. self-contained 컨텍스트.\n"
        "첨부: results_exp1.jsonl(원본 180행), results_exp1.csv(평탄화), "
        "summary_exp1.txt(집계), run_180.log, experiment1_results_bundle.zip(전부 묶음).\n\n"
        "── 집계 요약 ──\n" + body + "\n— msqa 자동 발송(SMTP)\n"
    )
    attachments = [
        RESULTS / "summary_exp1.txt",
        RESULTS / "results_exp1.csv",
        RESULTS / "results_exp1.jsonl",
        RESULTS / "run_180.log",
        RESULTS / "experiment1_results_bundle.zip",
    ]
    subject = "[실험1·CrewAI] 180-run 완료 — TSR 64.4%, 비용 $2.74, 오류 0"
    try:
        sent = send(subject, body, attachments, to=args.to)
    except MailConfigError as e:
        print(f"[설정오류] {e}"); return 2
    except Exception as e:  # noqa: BLE001
        print(f"[발송실패] {type(e).__name__}: {e}"); return 1
    total = sum(p.stat().st_size for p in attachments if p.exists())
    print(f"[발송성공] → {', '.join(sent)} | 첨부 {sum(p.exists() for p in attachments)}개, {total:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
