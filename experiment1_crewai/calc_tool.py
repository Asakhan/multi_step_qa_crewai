"""calc_tool.py — 안전한 수치 계산 도구 (ast 기반, eval 금지).
Solver 에이전트가 다단계 수치 계산을 외부화하는 데 사용한다."""
from __future__ import annotations
import ast, operator, re

_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod}
_UNOPS = {ast.USub: operator.neg, ast.UAdd: operator.pos}


def safe_eval(expr: str) -> float:
    """수식 문자열을 안전하게 평가한다. 콤마·통화·% 기호는 제거."""
    expr = expr.replace(",", "").replace("$", "").replace("%", "").strip()
    tree = ast.parse(expr, mode="eval")

    def _ev(node):
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp):
            fn = _BINOPS.get(type(node.op))
            if fn is None:
                raise ValueError(f"unsupported op: {type(node.op).__name__}")
            r = _ev(node.right)
            if fn is operator.truediv and r == 0:
                raise ZeroDivisionError("division by zero")
            return fn(_ev(node.left), r)
        if isinstance(node, ast.UnaryOp):
            fn = _UNOPS.get(type(node.op))
            if fn is None:
                raise ValueError("unsupported unary op")
            return fn(_ev(node.operand))
        raise ValueError(f"disallowed expr element: {ast.dump(node)}")

    return _ev(tree)


def calculate(expression: str, steps: list[str] | None = None, round_digits: int = 5) -> dict:
    """단일 또는 다단계 계산. 다단계는 steps 리스트, '#N'으로 N번째(0-indexed) 결과 참조.
    예: calculate('153.7 - 139.9', steps=['153.7 - 139.9', '#0 / 139.9'])"""
    parts, step_results = [], []
    try:
        if steps:
            prev = []
            for i, s in enumerate(steps):
                resolved = s
                for j, v in enumerate(prev):
                    resolved = resolved.replace(f"#{j}", str(v))
                val = round(safe_eval(resolved), round_digits)
                prev.append(val)
                step_results.append({"step": i + 1, "expression": resolved, "result": val})
                parts.append(f"Step {i+1}: {resolved} = {val}")
            final = prev[-1]
        else:
            expr = expression.strip().split("/")[-1].strip() if expression.count("/") and "=" not in expression else expression
            final = round(safe_eval(expression), round_digits)
            parts.append(f"{expression} = {final}")
        return {"status": "ok", "result": final, "step_results": step_results,
                "calculation_str": " / ".join(parts), "error": None}
    except Exception as e:
        return {"status": "error", "result": None, "step_results": step_results,
                "calculation_str": "", "error": str(e)}
