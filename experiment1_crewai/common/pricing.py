"""pricing.py — 모델별 1M 토큰당 USD 단가 (논문 3장 단가표)."""
PRICING = {
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},  # USD per 1M tokens
}

def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    p = PRICING[model]
    return input_tokens / 1_000_000 * p["input"] + output_tokens / 1_000_000 * p["output"]
