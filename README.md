# multi_step_qa_crewai

다단계 수치 추론 문서 질의응답에서 이종 LLM 오케스트레이션 구조의 정확도-비용 파레토 분석 — **CrewAI 실험(실험1) 소스**.

논문 3장 **실험1**: 역할 기반 위임(**근거추출 → 풀이 → 검증**) 순차 협업으로, 검증을 **항상** 수행하고 FAIL 시 **1회만** 재풀이하는 CrewAI 파이프라인의 정확도·토큰·비용을 측정한다.

---

## 1. 실험 사양

| 항목 | 사양 |
|---|---|
| 오케스트레이션 | 역할 기반 위임: 근거추출 → 풀이 → 검증 (순차) |
| 검증 | 풀이 후 **항상** 검증, FAIL 시 **1회만** 재풀이 |
| 기반 LLM | `gemini-2.5-flash` 단일, `temperature=0`, `max_tokens` 큰 값(기본 65535) |
| 컨텍스트 | **self-contained** — 문항별 `context_chunks` 전체 투입, 검색·임베딩·전역 인덱스 금지 |
| 데이터 | K-DART-QA 40 + FinQA 20 = **60문항**, 각 3회 = **180 run** |
| 채점 | 보정 채점기(단위 정규화·%↔소수 정합·상대오차 1%·텍스트형 분기) |
| 토큰 | 네이티브 provider usage(정식, thinking 포함) + **tiktoken(cl100k_base) 교차검증** 병기 |
| 비용 | gemini-2.5-flash 단가표(입력 $0.30 / 출력 $2.50 per 1M) |
| 종속변수 | TSR, Token(입출력 분리), Cost, TPS(총토큰/성공수), 기권율 |

> CrewAI 1.14.x 는 litellm 이 선택 의존성이라, 본 구현은 **네이티브 google-genai provider**로 동작하고
> 토큰은 CrewAI **이벤트버스**(`LLMCallCompletedEvent`)로 계측한다. 출력 토큰은 gemini *thinking* 토큰을
> 포함하므로(`total − prompt`) tiktoken(가시 텍스트만) 교차값보다 크며, 이는 실제 청구액과 일치한다.

---

## 2. 디렉터리 구조

```
experiment1_crewai/
├── .env.example          # 키/SMTP 템플릿 (값 비움)
├── requirements.txt
├── data/                 # 사용자 업로드(커밋 제외): kdart_finqa.jsonl, finqa.jsonl
├── common/
│   ├── data_loader.py    # 두 jsonl 로드 → 60문항 통합 + 존재·스키마·문항수 검증
│   ├── context_adapter.py# context_chunks 전체 직렬화 (self-contained)
│   ├── scorer.py         # 보정 채점기 (세 실험 공통)
│   ├── token_meter.py    # tiktoken 교차검증
│   └── pricing.py        # gemini-2.5-flash 단가 → USD
├── calc_tool.py          # ast 기반 안전 계산기 (eval 금지)
├── crew_exp1.py          # 실험1 메인 (3역할 순차 Crew + resume)
├── summarize_exp1.py     # 집계 (TSR/Token/Cost/TPS/기권율 + dataset·task_type 분해)
├── send_results_email.py # 결과 SMTP 발송(첨부)
├── data_tools/
│   └── build_kdart_context.py  # kdart self-contained context 재생성기
└── results/              # 산출물(커밋 제외): results_exp1.jsonl 등
```

---

## 3. 설치

```bash
cd experiment1_crewai
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env        # 이후 .env 에 키 입력
```

`requirements.txt`: `pydantic>=2.11.9,<2.13`, `crewai==1.14.4`, `google-genai>=1.0.0`,
`python-dotenv>=1.2.2,<2`, `tiktoken>=0.7.0`.

`.env` 에 채울 값:

```
GOOGLE_API_KEY=...              # 필수 (gemini)
# 결과 메일 발송 시(선택)
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587                   # 465 면 자동 SSL
SMTP_USER=you@gmail.com
SMTP_PASSWORD=앱비밀번호16자리
MAIL_FROM=you@gmail.com
MAIL_TO=수신자@example.com
```

> `.env`, `data/`, `results/`, `.venv/` 는 `.gitignore` 로 커밋 제외된다. 키는 절대 커밋 금지.

---

## 4. 데이터 준비

`data/` 에 아래 두 파일을 둔다(FinQA-flat 스키마, 한 줄 = 한 문항):

```
id, question, gold_answer, gold_answer_unit, task_type,
evidence_chunks:[chunk_id...],
context_chunks:[{chunk_id, text}, ...]      # ← self-contained 컨텍스트(필수, 비어있지 않음)
```

- `finqa.jsonl` — FinQA 20문항
- `kdart_finqa.jsonl` — K-DART-QA 40문항

### kdart self-contained context 재생성

원본 K-DART 청크에서 표의 **연도/기수 헤더가 잘리면** 문항이 self-contained 가 아니게 된다
(예: `100|75|133` 의 연도 불명). `data_tools/build_kdart_context.py` 는 evidence 청크의
**섹션 내 ±윈도우** 청크를 모아 헤더 + 값 행을 함께 담는다:

```bash
.venv/bin/python data_tools/build_kdart_context.py \
  --qa <원본 qa_finqa_format.json> \
  --chunks-dir <원본 청크 디렉터리> \
  --out data/kdart_finqa.jsonl --window 3
```

> 생성된 `context_chunks` 는 비교 실험(LangGraph)과 **동일 파일**을 써야 한다(프레임워크 간 입력 동치).

---

## 5. 실행

```bash
.venv/bin/python crew_exp1.py --validate     # 데이터 검증만 (키 불필요)
.venv/bin/python crew_exp1.py --smoke 2       # 앞 2문항 스모크
.venv/bin/python crew_exp1.py                 # 본 실험 180 run (재개 지원)
.venv/bin/python summarize_exp1.py            # 집계 출력
.venv/bin/python send_results_email.py        # 결과 메일 발송(.env SMTP)
```

**재개(resume):** `results/results_exp1.jsonl` 에서 `success==1` 인 `run_id` 는 skip, 실패 기록은
제거 후 재실행. API 503/500 은 지수 백오프(최대 5회), 429(일 한도)는 안내 후 중단.

각 run 은 `results_exp1.jsonl` 에 한 줄 기록:
`run_id, id, dataset, task_type, run_index, question, gold_answer, gold_answer_unit,
final_answer, evidence, reasoning_trace, verify_result, retried, success, judge_flag,
is_abstention, input/output/total_tokens, input/output_tokens_tiktoken, cost, latency,
timestamp, error_message`.

---

## 6. 산출물 & 집계

`summarize_exp1.py` 는 `results/results_exp1.jsonl` 을 읽어 종속변수를 **전체 / dataset(kdart·finqa) /
task_type(T1~T5)** 로 분해 출력한다:

- **TSR** (성공/전체), **기권율**, 오류·재풀이·검토플래그 건수
- **Token** — usage(정식) 및 tiktoken 교차값, 입출력 분리
- **Cost** (USD 합·문항당), **TPS**(총토큰/성공수), 평균 지연

결과를 메일로 받으려면 `.env` 의 SMTP 값을 채운 뒤 `send_results_email.py` 를 실행한다
(`results/` 의 jsonl·csv·summary·log 를 첨부).

> 단가 출처: Google 공식 가격표 gemini-2.5-flash 입력 $0.30 / 출력 $2.50(thinking 포함) per 1M
> (`common/pricing.py`). 재현 시점에 단가가 바뀌었다면 이 파일만 수정한다.

---

## 7. 주의

- self-contained 통제: 검색·임베딩·전역 인덱스 **금지**. 오직 문항 동봉 `context_chunks` 만 컨텍스트로 투입.
- 채점은 `common/scorer.py`, 비용은 `common/pricing.py` 단일 소스 사용(세 실험 공통).
- 배수 단위(백만원/억원 등) 정답은 채점기가 gold 를 *맨숫자*로 보관 — 모델은 단위 변환·부착 없이 표의 숫자를 그대로 출력해야 한다(프롬프트에 명시).
