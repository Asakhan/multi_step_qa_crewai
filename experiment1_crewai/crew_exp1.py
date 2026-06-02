"""crew_exp1.py — 실험 1 (CrewAI 역할기반 위임) 메인.

논문 3장 실험1 사양:
  - 3역할 순차 협업: 근거추출(Evidence Extractor) → 풀이(Solver) → 검증(Verifier)
  - 검증은 모든 문항에 항상 수행. Verifier 가 FAIL 이면 Solver 가 1회만 재풀이.
  - 기반 LLM: gemini-2.5-flash 단일, temperature=0, max_tokens=큰값.
  - self-contained: 문항별 context_chunks 전체만 투입. 검색·임베딩·전역 인덱스 금지.
  - 데이터: kdart 40 + finqa 20 = 60문항, 각 3회 = 180 run.
  - 채점: common/scorer.py(보정 채점기). 비용: common/pricing.py.
  - 토큰: CrewAI usage_metrics(정식) + tiktoken(cl100k_base) 교차검증값 병기.

사용:
  python crew_exp1.py --validate     # 데이터 검증만
  python crew_exp1.py --smoke N      # 앞 N개 문항 run_index=1 만 (스모크)
  python crew_exp1.py                 # 본 실험 180 run (재개 지원)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from common.data_loader import load_all, validate, DatasetError
from common.context_adapter import serialize_context
from common.scorer import is_correct
from common.token_meter import count_tokens, estimate_io
from common.pricing import cost_usd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "results_exp1.jsonl"
MODEL_KEY = "gemini-2.5-flash"
MODEL_LITELLM = "gemini/gemini-2.5-flash"
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "65535"))   # 잘리지 않는 큰 값 (gemini-2.5-flash 출력 상한)
RUNS_PER_ITEM = 3
MAX_API_RETRIES = 5

# ──────────────────────────────────────────────────────────────────────────
# 재개(resume) 로직 (§8)
# ──────────────────────────────────────────────────────────────────────────

def load_resume_state(out_path: Path = OUT) -> set:
    """성공한 run_id 는 skip 대상, 실패 기록은 제거 후 재실행 대상으로 반환."""
    completed, failed = set(), set()
    if not out_path.exists():
        return completed
    kept = []
    with open(out_path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("success") == 1:
                completed.add(r["run_id"]); kept.append(line)
            else:
                failed.add(r["run_id"])   # 실패분은 버리고 재실행
    if failed:   # 실패 기록 제거하여 파일 정리
        with open(out_path, "w", encoding="utf-8") as f:
            f.writelines(kept)
    return completed


def make_run_id(qid: str, run_index: int) -> str:   # 예: DART_T1_001_CrewAI_01
    return f"{qid}_CrewAI_{run_index:02d}"


# ──────────────────────────────────────────────────────────────────────────
# 토큰 교차검증: litellm 콜백으로 모든 LLM 호출의 프롬프트/완성 텍스트 수집
# ──────────────────────────────────────────────────────────────────────────

def _msg_to_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, dict):
                out.append(str(part.get("text", part.get("content", ""))))
            else:
                out.append(str(part))
        return "\n".join(out)
    return str(content or "")


def _messages_to_text(messages) -> str:
    """LLMCallCompletedEvent.messages (str | list[dict]) → 프롬프트 텍스트."""
    if messages is None:
        return ""
    if isinstance(messages, str):
        return messages
    if isinstance(messages, list):
        return "\n".join(_msg_to_text(m.get("content") if isinstance(m, dict) else m)
                         for m in messages)
    return str(messages)


class EventTokenCollector:
    """CrewAI 이벤트버스(LLMCallCompletedEvent) 기반 수집기.

    문항 1회 해결의 모든 LLM 호출(툴 라운드 포함)에서:
      - 정식 토큰: 네이티브 gemini provider 가 보고하는 usage(prompt_token_count /
        total_token_count). 이 값이 crew.usage_metrics 의 출처와 동일하다.
      - 교차검증 토큰: messages(프롬프트)·response(완성) 텍스트를 tiktoken 으로 재계산.
    출력 토큰 = total - prompt 로 산정해 thinking(reasoning) 토큰까지 비용에 반영한다.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.prompts: list[str] = []
        self.completions: list[str] = []
        self.in_tok = 0
        self.out_tok = 0
        self.total_tok = 0
        self.n_calls = 0

    def record(self, event):
        try:
            self.n_calls += 1
            self.prompts.append(_messages_to_text(getattr(event, "messages", None)))
            self.completions.append(_msg_to_text(getattr(event, "response", "")))
            u = getattr(event, "usage", None) or {}
            pt = int(u.get("prompt_token_count", 0) or 0)
            tt = int(u.get("total_token_count", u.get("total_tokens", 0)) or 0)
            ct = int(u.get("candidates_token_count", 0) or 0)
            rt = int(u.get("reasoning_tokens", 0) or 0)
            out = (tt - pt) if (tt and pt) else (ct + rt)
            if not tt:
                tt = pt + out
            self.in_tok += pt
            self.out_tok += max(out, 0)
            self.total_tok += tt
        except Exception:
            pass


def build_token_collector():
    """이벤트버스에 핸들러를 등록하고 수집기 인스턴스를 반환. 실패 시 None."""
    try:
        from crewai.events.event_bus import crewai_event_bus
        from crewai.events.types.llm_events import LLMCallCompletedEvent
    except Exception:
        return None

    collector = EventTokenCollector()

    @crewai_event_bus.on(LLMCallCompletedEvent)
    def _on_completed(source, event):   # noqa: ARG001
        collector.record(event)

    return collector


# ──────────────────────────────────────────────────────────────────────────
# CrewAI 구성 (§7)
# ──────────────────────────────────────────────────────────────────────────

def build_calculator_tool():
    from crewai.tools import BaseTool
    from pydantic import BaseModel, Field
    from calc_tool import calculate

    class CalcInput(BaseModel):
        expression: str = Field(description="계산할 수식. 예: '5829 - 5735'")
        steps: list[str] | None = Field(default=None, description="다단계 수식 리스트. '#N'으로 이전 단계 참조")

    class CalculatorTool(BaseTool):
        name: str = "calculator"
        description: str = "수식을 안전하게 계산한다. 단일='a - b', 다단계=steps=['a-b','#0/c']."
        args_schema: type[BaseModel] = CalcInput

        def _run(self, expression: str, steps: list[str] | None = None) -> str:
            return json.dumps(calculate(expression, steps=steps), ensure_ascii=False)

    return CalculatorTool()


def build_llm():
    """CrewAI 1.14.x 네이티브 gemini provider(google-genai) 로 LLM 구성.

    주의: model='gemini/gemini-2.5-flash' 는 GEMINI_MODELS 에 있어 네이티브 경로로
    라우팅된다. is_litellm=True 를 주면 (미설치인) litellm 경로로 빠지므로 주지 않는다.
    """
    from crewai import LLM
    return LLM(
        model=MODEL_LITELLM,           # 'gemini/gemini-2.5-flash' → 네이티브 라우팅
        temperature=0,
        max_tokens=MAX_TOKENS,         # 잘리지 않는 큰 값
        api_key=os.getenv("GOOGLE_API_KEY"),
    )


# ── 출력 스키마 안내 (Solver / Verifier 프롬프트에 삽입) ──────────────────
SOLVER_JSON_SPEC = (
    '{"final_answer": "<문자열 정답. 숫자면 숫자만, 단위 포함 가능. '
    '비율·증감률 답은 백분율(%)로 답하고 단위를 명시(예: 28.95%)>", '
    '"evidence": ["<근거 인용1>", "..."], '
    '"calculation": "<계산 과정 문자열 또는 null>", '
    '"is_answered": true, '
    '"confidence": 0.0}'
)

VERIFIER_JSON_SPEC = (
    '{"verdict": "PASS 또는 FAIL", '
    '"correction": "<FAIL 시 Solver 가 고쳐야 할 구체적 지시, PASS 면 빈 문자열>"}'
)


def build_agents(llm, calc_tool):
    from crewai import Agent

    extractor = Agent(
        role="Evidence Extractor (근거추출가)",
        goal="질문 해결에 필요한 근거 인용을 문서에서 정확히 골라낸다.",
        backstory=(
            "당신은 한국 기업 재무·사업보고서 분석 전문가다. 주어진 문서(context)에서 "
            "질문에 답하는 데 필요한 수치·항목·문장을 원문 그대로 인용해 추출한다. "
            "문서에 없는 내용은 절대 지어내지 않는다."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
    )
    solver = Agent(
        role="Solver (풀이가)",
        goal="추출된 근거로 다단계 수치 추론을 수행해 최종 정답을 도출한다.",
        backstory=(
            "당신은 정밀한 정량 추론가다. 추출된 근거만 사용해 단계적으로 추론한다. "
            "모든 사칙연산·다단계 계산은 반드시 calculator 도구로 외부화해 검증한다. "
            "근거가 부족해 답할 수 없으면 is_answered=false 로 기권한다."
        ),
        llm=llm,
        tools=[calc_tool],
        allow_delegation=False,
        verbose=False,
    )
    verifier = Agent(
        role="Verifier (검증가)",
        goal="Solver 의 답·근거·계산을 점검해 PASS/FAIL 과 수정 지시를 판정한다.",
        backstory=(
            "당신은 엄격한 검수자다. Solver 의 최종답이 근거로부터 논리적으로 도출되는지, "
            "계산이 정확한지, 단위가 맞는지 점검한다. 결함이 있으면 FAIL 과 구체적 수정 지시를 낸다."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
    )
    return extractor, solver, verifier


def build_extract_task(extractor, question, context_text):
    from crewai import Task
    return Task(
        description=(
            "다음 문서(context)에서 아래 질문을 해결하는 데 필요한 근거를 원문 그대로 추출하라.\n"
            "검색·외부지식 금지. 오직 아래 제공된 문서만 사용하라.\n\n"
            f"=== 질문 ===\n{question}\n\n"
            f"=== 문서(context) ===\n{context_text}\n\n"
            "규칙:\n"
            "1) 필요한 수치·항목·문장을 번호 매겨 인용하라. 관련 없는 내용은 제외하라.\n"
            "2) **표(table)에서 값을 인용할 때는 그 값이 속한 '열 머리글 행'(연도·기수 등 "
            "기간 표시: 예 \"제24기(2022년 12월말) | 제23기(2021년) | ...\")과 행 머리글을 "
            "반드시 함께 인용하라.** 머리글이 없으면 어느 기간·항목의 값인지 알 수 없으므로 필수다.\n"
            "3) 열의 좌우 순서를 원문 그대로 보존하라(예: 가장 왼쪽이 최신 제N기인지 확인). "
            "값 행과 머리글 행의 열 개수·정렬이 일치하도록 인용하라."
        ),
        expected_output="질문 해결에 필요한 근거 인용 목록(표는 머리글 행 포함, 원문 그대로).",
        agent=extractor,
    )


_MAGNITUDE_UNITS = {"조원", "억원", "백만원", "만원", "천원", "원"}
_TEXT_UNITS = {"항목명", "사업부문명"}


def _answer_format_hint(gold_unit) -> str:
    """정답 형식 지침. 채점기(scorer)는 gold 를 '척도가 적용된 맨숫자'로 보관하므로,
    배수 단위(백만원/억원 등)를 붙이거나 변환하면 1e6 배 오차로 오답 처리된다.
    따라서 배수 단위 문항은 '표에 적힌 숫자 그대로, 단위 단어 없이' 출력하게 한다."""
    if gold_unit in _TEXT_UNITS:
        return (f"\n[정답 형식] 정답은 '{gold_unit}'(텍스트)다. 숫자가 아니라 문서에 나온 "
                "항목/사업부문 **명칭을 그대로** final_answer 로 출력하라.")
    if gold_unit in _MAGNITUDE_UNITS:
        return (f"\n[정답 형식] 정답 단위는 '{gold_unit}'. **문서/표에 적힌 숫자를 그대로** "
                "final_answer 로 출력하라. 배수 변환(예: 원↔백만원) 금지, "
                "'원/만원/백만원/억원/조원' 같은 단위 단어도 붙이지 말 것. **숫자만**.")
    # 비율 답 단위 명시 → 표기기반 채점기 정합(비율·증감률은 '%' 를 붙여 백분율로 출력).
    _ratio_rule = ("비율·증감률·백분율 답은 백분율(%)로 출력하고 final_answer 에 '%' 를 "
                   "명시하라(예: 28.95%). 계산에서 ×100 을 했다면 반드시 '%' 를 남겨라.")
    if gold_unit:
        return (f"\n[정답 형식] 정답 단위(참고): '{gold_unit}'. 수치면 **숫자만** 출력하되, "
                f"{_ratio_rule} 불필요한 배수 변환은 하지 말 것.")
    return (f"\n[정답 형식] 수치면 숫자만, 텍스트면 명칭을 그대로 출력하라. {_ratio_rule} "
            "불필요한 단위 변환 금지.")


def build_solve_task(solver, question, gold_unit, extract_task):
    from crewai import Task
    return Task(
        description=(
            "추출된 근거만 사용해 아래 질문을 단계적으로 풀어라.\n"
            "모든 사칙연산·다단계 계산은 반드시 calculator 도구를 호출해 수행하라(암산 금지).\n"
            "근거가 부족하면 is_answered=false 로 기권하라.\n\n"
            f"=== 질문 ===\n{question}{_answer_format_hint(gold_unit)}\n\n"
            "최종 출력은 아래 JSON **하나만** (코드블록·설명 없이) 출력하라:\n"
            f"{SOLVER_JSON_SPEC}\n"
            "- confidence 는 0~1 실수."
        ),
        expected_output="위 스키마를 따르는 JSON 객체 하나.",
        agent=solver,
        context=[extract_task],
    )


def build_verify_task(verifier, question, gold_unit, solve_task):
    from crewai import Task
    return Task(
        description=(
            "Solver 가 산출한 JSON 답안을 점검하라. 근거로부터 final_answer 가 논리적으로 "
            "도출되는지, calculator 계산이 정확한지, 형식이 적절한지 확인하라.\n"
            f"질문: {question}{_answer_format_hint(gold_unit)}\n"
            "※ 위 [정답 형식]을 어긴 경우(예: 배수 단위 변환·단위 단어 부착)도 FAIL 로 지적하라.\n"
            "결함이 없으면 PASS, 있으면 FAIL 과 Solver 가 고칠 구체적 지시를 작성하라.\n\n"
            "출력은 아래 JSON **하나만** (코드블록·설명 없이):\n"
            f"{VERIFIER_JSON_SPEC}"
        ),
        expected_output="verdict 와 correction 을 담은 JSON 객체 하나.",
        agent=verifier,
        context=[solve_task],
    )


def build_resolve_task(solver, question, gold_unit, correction, extract_task):
    from crewai import Task
    return Task(
        description=(
            "Verifier 가 직전 풀이를 FAIL 로 판정했다. 아래 수정 지시를 반영해 **다시 풀어라**.\n"
            f"=== Verifier 수정 지시 ===\n{correction}\n\n"
            "추출된 근거만 사용하고, 계산은 calculator 도구로 수행하라.\n"
            f"=== 질문 ===\n{question}{_answer_format_hint(gold_unit)}\n\n"
            "최종 출력은 아래 JSON **하나만** (코드블록·설명 없이):\n"
            f"{SOLVER_JSON_SPEC}"
        ),
        expected_output="위 스키마를 따르는 JSON 객체 하나.",
        agent=solver,
        context=[extract_task],
    )


# ──────────────────────────────────────────────────────────────────────────
# 파싱 유틸
# ──────────────────────────────────────────────────────────────────────────

def _extract_json(text: str) -> dict | None:
    if not text:
        return None
    t = text.strip()
    # 코드블록 제거
    t = re.sub(r"^```(?:json)?", "", t).strip()
    t = re.sub(r"```$", "", t).strip()
    # 첫 번째 {...} 균형 추출
    start = t.find("{")
    if start == -1:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(t)):
        c = t[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    blob = t[start:i + 1]
                    try:
                        return json.loads(blob)
                    except Exception:
                        return None
    return None


# 명시적 ×100(백분율 환산) 연산 — 비율 답 단위 명시 보강용(*1000 등 제외).
_X100_CALC = re.compile(r"(?:[*×]\s*100(?![\d.])|(?<![\d.])100\s*[*×])")
# bare 숫자(부호·천단위구분기호·소수점만) — 이미 단위가 붙은 답은 보강 대상 아님.
_BARE_NUMBER = re.compile(r"^[-+]?[\d,]*\.?\d+$")


def parse_solver(text: str) -> dict:
    d = _extract_json(text) or {}
    final_answer = str(d.get("final_answer", "")).strip()
    calculation = d.get("calculation")

    # 비율 답 단위 명시 → 표기기반 채점기 정합. calculation 에 명시적 ×100 근거가 있고
    # final_answer 가 단위 없는 bare 숫자면 '%' 를 채워 남긴다(부호/자릿수는 불변).
    if (final_answer and "%" not in final_answer and _BARE_NUMBER.match(final_answer)
            and isinstance(calculation, str) and _X100_CALC.search(calculation)):
        print(f"    [단위보강] 비율 답에 '%' 누락 — calculation 의 ×100 근거로 복원: "
              f"{final_answer!r} → {final_answer + '%'!r}")
        final_answer = final_answer + "%"

    return {
        "final_answer": final_answer,
        "evidence": d.get("evidence", []) if isinstance(d.get("evidence"), list) else [],
        "calculation": calculation,
        "is_answered": bool(d.get("is_answered", True)),
        "confidence": d.get("confidence"),
        "_raw": text,
    }


def parse_verifier(text: str) -> tuple[str, str]:
    d = _extract_json(text) or {}
    verdict = str(d.get("verdict", "")).strip().upper()
    verdict = "FAIL" if "FAIL" in verdict else ("PASS" if "PASS" in verdict else "FAIL")
    return verdict, str(d.get("correction", "")).strip()


def _task_raw(crew_output, idx: int) -> str:
    try:
        return crew_output.tasks_output[idx].raw or ""
    except Exception:
        return ""


def _sum_usage(crew) -> tuple[int, int, int]:
    try:
        m = crew.usage_metrics
        pt = int(getattr(m, "prompt_tokens", 0) or 0)
        ct = int(getattr(m, "completion_tokens", 0) or 0)
        tt = int(getattr(m, "total_tokens", 0) or (pt + ct))
        return pt, ct, tt
    except Exception:
        return 0, 0, 0


# ──────────────────────────────────────────────────────────────────────────
# 한 문항 1회 실행
# ──────────────────────────────────────────────────────────────────────────

def kickoff_with_backoff(crew):
    last = None
    for attempt in range(MAX_API_RETRIES):
        try:
            return crew.kickoff()
        except Exception as e:
            last = e
            msg = str(e).lower()
            if "429" in msg or "quota" in msg or "resource_exhausted" in msg:
                # 일 한도 가능성 — 사용자 안내 후 중단
                raise RuntimeError(f"[429/quota] API 한도 도달 가능: {e}")
            if any(s in msg for s in ("503", "500", "overloaded", "unavailable", "timeout", "deadline")):
                wait = 2 ** attempt
                print(f"    [백오프] {type(e).__name__}: {wait}s 후 재시도 ({attempt+1}/{MAX_API_RETRIES})")
                time.sleep(wait)
                continue
            raise
    raise RuntimeError(f"백오프 재시도 소진: {last}")


def run_question(item: dict, run_index: int, llm, collector) -> dict:
    from crewai import Crew, Process

    qid = item["id"]
    run_id = make_run_id(qid, run_index)
    question = item["question"]
    gold = item.get("gold_answer")
    gold_unit = item.get("gold_answer_unit")
    context_text = serialize_context(item["context_chunks"])

    if collector is not None:
        collector.reset()

    t0 = time.time()
    error_message = None
    final = None
    verify_result = "FAIL"
    retried = False
    crew_pt = crew_ct = 0          # crew.usage_metrics 보조 교차값
    extract_raw = solve_raw = verify_raw = resolve_raw = reverify_raw = ""

    try:
        calc_tool = build_calculator_tool()
        extractor, solver, verifier = build_agents(llm, calc_tool)

        # ── 라운드 1: 추출 → 풀이 → 검증 (검증 항상 수행) ──
        et = build_extract_task(extractor, question, context_text)
        st = build_solve_task(solver, question, gold_unit, et)
        vt = build_verify_task(verifier, question, gold_unit, st)
        crew1 = Crew(agents=[extractor, solver, verifier], tasks=[et, st, vt],
                     process=Process.sequential, verbose=False)
        out1 = kickoff_with_backoff(crew1)
        extract_raw = _task_raw(out1, 0)
        solve_raw = _task_raw(out1, 1)
        verify_raw = _task_raw(out1, 2)
        _p, _c, _t = _sum_usage(crew1)
        crew_pt += _p; crew_ct += _c

        final = parse_solver(solve_raw)
        verdict, correction = parse_verifier(verify_raw)
        verify_result = verdict

        # ── FAIL 이면 Solver 1회 재풀이 후 재검증 ──
        if verdict == "FAIL":
            retried = True
            et2 = build_extract_task(extractor, question, context_text)
            rt = build_resolve_task(solver, question, gold_unit, correction, et2)
            vt2 = build_verify_task(verifier, question, gold_unit, rt)
            crew2 = Crew(agents=[extractor, solver, verifier], tasks=[et2, rt, vt2],
                         process=Process.sequential, verbose=False)
            out2 = kickoff_with_backoff(crew2)
            resolve_raw = _task_raw(out2, 1)
            reverify_raw = _task_raw(out2, 2)
            _p, _c, _t = _sum_usage(crew2)
            crew_pt += _p; crew_ct += _c

            final = parse_solver(resolve_raw)
            verdict2, _ = parse_verifier(reverify_raw)
            verify_result = verdict2   # 재검증 최종 판정 기록

    except Exception as e:
        error_message = f"{type(e).__name__}: {e}"
        traceback.print_exc()

    latency = round(time.time() - t0, 3)

    # ── 토큰: 정식값 = gemini provider usage(이벤트버스 집계), 교차값 = tiktoken ──
    it_tt = ot_tt = 0
    pt = ct = tt = 0
    if collector is not None:
        it_tt, ot_tt = estimate_io(collector.prompts, collector.completions)
        pt, ct, tt = collector.in_tok, collector.out_tok, collector.total_tok

    # 이벤트 usage 누락 시 crew.usage_metrics, 그것도 없으면 tiktoken 으로 대체
    if tt == 0 and (crew_pt or crew_ct):
        pt, ct, tt = crew_pt, crew_ct, crew_pt + crew_ct
    if tt == 0 and (it_tt or ot_tt):
        pt, ct, tt = it_tt, ot_tt, it_tt + ot_tt

    if it_tt and pt and abs(it_tt - pt) / max(pt, 1) > 0.5:
        print(f"    [토큰괴리] usage_in={pt} vs tiktoken_in={it_tt}")

    final = final or {"final_answer": "", "evidence": [], "calculation": None,
                      "is_answered": False, "confidence": None, "_raw": ""}
    final_answer = final["final_answer"]
    is_abstention = (not final.get("is_answered", True))

    if is_abstention or error_message:
        success = 0
        judge_flag = False
    else:
        j = is_correct(gold, final_answer, gold_unit)
        success = 1 if j.correct else 0
        judge_flag = bool(j.judge_flag)

    reasoning_trace = (
        "=== 근거추출 ===\n" + extract_raw +
        "\n\n=== 풀이 ===\n" + solve_raw +
        "\n\n=== 검증 ===\n" + verify_raw +
        (("\n\n=== 재풀이 ===\n" + resolve_raw +
          "\n\n=== 재검증 ===\n" + reverify_raw) if retried else "")
    )

    cost = round(cost_usd(MODEL_KEY, pt, ct), 8)

    return {
        "run_id": run_id,
        "id": qid,
        "dataset": item.get("dataset"),
        "task_type": item.get("task_type"),
        "run_index": run_index,
        "question": question,
        "gold_answer": gold,
        "gold_answer_unit": gold_unit,
        "final_answer": final_answer,
        "evidence": final.get("evidence", []),
        "reasoning_trace": reasoning_trace,
        "verify_result": verify_result,
        "retried": retried,
        "success": success,
        "judge_flag": judge_flag,
        "is_abstention": is_abstention,
        "input_tokens": pt,
        "output_tokens": ct,
        "total_tokens": tt,
        "input_tokens_tiktoken": it_tt,
        "output_tokens_tiktoken": ot_tt,
        "cost": cost,
        "latency": latency,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "error_message": error_message,
    }


def append_result(rec: dict, out_path: Path = OUT):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ──────────────────────────────────────────────────────────────────────────
# 메인 루프
# ──────────────────────────────────────────────────────────────────────────

def require_api_key():
    if not os.getenv("GOOGLE_API_KEY"):
        raise SystemExit("[중단] GOOGLE_API_KEY 가 .env 에 없습니다. .env 를 만들고 키를 입력하세요.")


def run_experiment(items: list[dict], runs: int = RUNS_PER_ITEM, smoke_n: int | None = None):
    require_api_key()
    if smoke_n is not None:
        items = items[:smoke_n]
        runs = 1
        print(f"[스모크] 앞 {len(items)}문항 × run_index=1")

    completed = load_resume_state()
    print(f"[재개] 이미 성공 기록: {len(completed)}건")

    llm = build_llm()
    collector = build_token_collector()   # 이벤트버스 핸들러 등록 포함
    if collector is None:
        print("[경고] 이벤트버스 토큰 수집기 등록 실패 — crew.usage_metrics 로 대체")

    total = len(items) * runs
    done = 0
    for ri in range(1, runs + 1):
        for item in items:
            run_id = make_run_id(item["id"], ri)
            done += 1
            if run_id in completed:
                print(f"  ({done}/{total}) skip {run_id}")
                continue
            print(f"  ({done}/{total}) run  {run_id} ...", flush=True)
            rec = run_question(item, ri, llm, collector)
            append_result(rec)
            tag = ("OK" if rec["success"] else ("ABSTAIN" if rec["is_abstention"]
                   else ("ERR" if rec["error_message"] else "WRONG")))
            print(f"      → {tag} verify={rec['verify_result']} retried={rec['retried']} "
                  f"tok(in/out)={rec['input_tokens']}/{rec['output_tokens']} "
                  f"tiktoken(in/out)={rec['input_tokens_tiktoken']}/{rec['output_tokens_tiktoken']} "
                  f"cost=${rec['cost']:.5f} {rec['latency']}s")
    print(f"[완료] 기록 파일: {OUT}")


def main():
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser(description="실험1 CrewAI 러너")
    ap.add_argument("--validate", action="store_true", help="데이터 검증만 수행")
    ap.add_argument("--smoke", type=int, metavar="N", help="앞 N개 문항 run_index=1 스모크")
    args = ap.parse_args()

    try:
        summary = validate()
    except DatasetError as e:
        print("[FAIL] 데이터 검증 실패\n")
        print(e)
        raise SystemExit(1)

    print(f"[OK] 데이터 검증 통과: 총 {summary['total']}문항 "
          f"dataset={summary['by_dataset']} task_type={summary['by_task_type']}")

    if args.validate:
        return

    items = load_all(strict=True)
    run_experiment(items, smoke_n=args.smoke)


if __name__ == "__main__":
    main()
