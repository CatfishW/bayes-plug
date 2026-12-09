"""Deterministic, leakage-free verifiers for Math (GSM8K/MATH/AIME) and General Reasoning (BBH/BBEH/USR)."""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile
from typing import Optional

try:
    import sympy  # type: ignore
    from sympy.parsing.latex import parse_latex  # type: ignore
except Exception:
    sympy = None
    parse_latex = None


_FINAL_ANSWER_PATTERNS = [
    re.compile(r"(?:the\s+)?final\s+answer\s*(?:is\s*:?|:)\s*(.+)", re.IGNORECASE),
    re.compile(r"####\s*(.+)", re.IGNORECASE),
    re.compile(r"answer\s*(?:is\s*:?|:)\s*(.+)", re.IGNORECASE),
]
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*", re.DOTALL | re.IGNORECASE)
_NUM_EXTRACT_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?")
_OPT_RE = re.compile(r"\(([A-Za-z])\)")


def strip_thinking(text: str) -> str:
    """Remove private <think>...</think> chain when grading final answer, falling back gracefully."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    if cleaned:
        return cleaned
    # If model hit token cap inside <think>, still inspect the tail for boxed/explicit answer
    return _UNCLOSED_THINK_RE.sub("", text).strip() or text


def extract_boxed(text: str) -> Optional[str]:
    """Extract the last balanced \\boxed{...} expression from text."""
    if not text:
        return None
    idx = text.rfind("\\boxed{")
    if idx == -1:
        idx = text.rfind("\\fbox{")
        if idx == -1:
            return None
        start = idx + len("\\fbox{")
    else:
        start = idx + len("\\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        i += 1
    if depth == 0:
        return text[start : i - 1].strip()
    return None


def extract_final_answer(completion: str, domain: str = "math") -> str:
    """Extract canonical answer string from an LLM completion."""
    if not completion:
        return ""
    text = strip_thinking(completion)

    # 1. Prefer \boxed{...} anywhere in cleaned text (or full text if inside think)
    boxed = extract_boxed(text) or extract_boxed(completion)
    if boxed is not None:
        return boxed.strip()

    # 2. Check explicit answer markers on the last matching line
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for line in reversed(lines):
        for pat in _FINAL_ANSWER_PATTERNS:
            m = pat.search(line)
            if m:
                cand = m.group(1).strip().rstrip(".")
                b_in = extract_boxed(cand)
                return b_in if b_in is not None else cand

    # 3. Domain-specific fallback
    if domain == "math":
        # Check last 3 non-empty lines for a numeric value
        tail = " ".join(lines[-3:]) if lines else text
        nums = _NUM_EXTRACT_RE.findall(tail)
        if nums:
            return nums[-1].replace(",", "").strip()
    return lines[-1].rstrip(".") if lines else text.strip()


def _normalize_math_str(expr: str) -> str:
    s = expr.strip()
    s = s.replace("$", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\,", "").replace("\\!", "").replace("\\;", "").replace("\\ ", "")
    s = s.replace("\\%", "%").replace("^{\\circ}", "").replace("^\\circ", "").replace("\\circ", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\s+", "", s)
    # Remove trailing period or unit words if purely numeric prefix
    s = s.rstrip(".")
    # Remove thousands commas inside digits: 1,234 -> 1234 (preserve tuples like (1,2))
    if not (s.startswith("(") and s.endswith(")")):
        s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    # Remove leading variable assignment like x=42 -> 42 when RHS is simple
    if "=" in s and not s.startswith("("):
        parts = s.split("=")
        if len(parts) == 2 and len(parts[0]) <= 6 and parts[1]:
            s = parts[1]
    return s


def _try_parse_float(s: str) -> Optional[float]:
    s = s.strip()
    if s.endswith("%"):
        base = _try_parse_float(s[:-1])
        return None if base is None else base / 100.0
    # Simple fraction a/b or \frac{a}{b}
    m_frac = re.fullmatch(r"(-?)\\frac\{([^{}]+)\}\{([^{}]+)\}", s)
    if m_frac:
        sign = -1.0 if m_frac.group(1) == "-" else 1.0
        num = _try_parse_float(m_frac.group(2))
        den = _try_parse_float(m_frac.group(3))
        if num is not None and den is not None and abs(den) > 1e-12:
            return sign * num / den
    if "/" in s and s.count("/") == 1:
        a, b = s.split("/")
        fa = _try_parse_float(a)
        fb = _try_parse_float(b)
        if fa is not None and fb is not None and abs(fb) > 1e-12:
            return fa / fb
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def _latex_to_sympy_expr(s: str):
    if sympy is None:
        return None
    # Lightweight deterministic LaTeX -> SymPy conversion without heavy antlr dependency
    t = s
    # Replace \frac{a}{b} iteratively
    for _ in range(5):
        nt = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", t)
        if nt == t:
            break
        t = nt
    for _ in range(5):
        nt = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", t)
        if nt == t:
            break
        t = nt
    t = t.replace("\\pi", "pi").replace("\\cdot", "*").replace("\\times", "*")
    t = t.replace("^", "**")
    t = re.sub(r"(\d)(pi|sqrt|\()", r"\1*\2", t)
    t = re.sub(r"(\))(\d|pi|sqrt|\()", r"\1*\2", t)
    try:
        return sympy.sympify(t, locals={"pi": sympy.pi, "sqrt": sympy.sqrt, "E": sympy.E})
    except Exception:
        return None


def grade_math_answer(completion: str, target: str) -> bool:
    """Grade a math completion against a reference target string."""
    pred_raw = extract_final_answer(completion, domain="math")
    gold_raw = extract_boxed(target) or target
    # Strip GSM8K #### prefix if present in gold
    if "####" in gold_raw:
        gold_raw = gold_raw.split("####")[-1].strip()

    p_norm = _normalize_math_str(pred_raw)
    g_norm = _normalize_math_str(gold_raw)
    if not p_norm or not g_norm:
        return False
    if p_norm.lower() == g_norm.lower():
        return True

    # Numeric float equivalence
    pf = _try_parse_float(p_norm)
    gf = _try_parse_float(g_norm)
    if pf is not None and gf is not None:
        if abs(pf - gf) <= 1e-5 * max(1.0, abs(gf)):
            return True
        # Handle percentage vs raw number mismatch (e.g. 50% vs 50)
        if (p_norm.endswith("%") != g_norm.endswith("%")) and (
            abs(pf * 100.0 - gf) <= 1e-4 or abs(pf - gf * 100.0) <= 1e-4
        ):
            return True

    # Symbolic equivalence via sympy
    pe = _latex_to_sympy_expr(p_norm)
    ge = _latex_to_sympy_expr(g_norm)
    if pe is not None and ge is not None:
        try:
            diff = sympy.simplify(pe - ge)
            if diff == 0:
                return True
            if abs(complex(diff.evalf())) < 1e-5:
                return True
        except Exception:
            pass

    return False


def _normalize_reasoning_str(s: str) -> str:
    s = s.strip()
    s = re.sub(r"^[\"'`*]+|[\"'`*]+$", "", s).strip()
    s = s.rstrip(".").strip()
    m = _OPT_RE.fullmatch(s)
    if m:
        return f"({m.group(1).upper()})"
    if len(s) == 1 and s.isalpha():
        return s.upper()
    return re.sub(r"\s+", " ", s).lower()


def grade_reasoning_answer(completion: str, target: str) -> bool:
    """Grade BBH/BBEH/USR general reasoning completions."""
    pred_raw = extract_final_answer(completion, domain="reasoning")
    p_norm = _normalize_reasoning_str(pred_raw)
    g_norm = _normalize_reasoning_str(target)
    if not p_norm or not g_norm:
        return False
    if p_norm == g_norm:
        return True
    # Match option letter (A) vs A vs (A) text
    m_g = _OPT_RE.fullmatch(g_norm)
    if m_g:
        letter = m_g.group(1).lower()
        p_low = p_norm.lower()
        if p_low == letter or p_low == f"({letter})" or p_low.startswith(f"({letter})") or p_low.startswith(f"{letter}."):
            return True
    # Match numeric equivalence inside reasoning tasks (e.g., multistep arithmetic, object counting)
    pf = _try_parse_float(_normalize_math_str(pred_raw))
    gf = _try_parse_float(_normalize_math_str(target))
    if pf is not None and gf is not None and abs(pf - gf) <= 1e-5:
        return True
    return False


_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_MCQ_TAIL_RE = re.compile(r"(?:\b(?:answer|option|choice)\s*(?:is\s*)?[:=]?\s*|\()([A-J])(?:\)|\b)", re.IGNORECASE)


def grade_mcq_answer(completion: str, target: str) -> bool:
    """Grade multi-choice (A-J) completions for GPQA-Diamond, MMLU-Pro, and ARC-Challenge."""
    gold = target.strip().upper()
    if len(gold) > 1:
        m_g = re.search(r"([A-J])", gold)
        gold = m_g.group(1) if m_g else gold
    if not gold:
        return False

    text = strip_thinking(completion)
    # 1. Prefer \boxed{...}
    boxed = extract_boxed(text) or extract_boxed(completion)
    if boxed is not None:
        b = _normalize_math_str(boxed).upper()
        b = re.sub(r"[^A-J]", "", b[:4])
        if b:
            return b[0] == gold

    # 2. Check explicit final answer markers
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for line in reversed(lines[-4:]):
        for pat in _FINAL_ANSWER_PATTERNS:
            m = pat.search(line)
            if m:
                cand = m.group(1).strip()
                m_let = re.search(r"\(?([A-J])\)?(?:\b|[.):\s]|$)", cand, re.IGNORECASE)
                if m_let:
                    return m_let.group(1).upper() == gold

    # 3. Fallback: scan last 3 lines for option marker
    tail = "\n".join(lines[-3:]) if lines else text
    matches = _MCQ_TAIL_RE.findall(tail)
    if matches:
        return matches[-1].upper() == gold
    if lines and re.fullmatch(r"\(?([A-J])\)?\.?", lines[-1], re.IGNORECASE):
        return re.sub(r"[^A-J]", "", lines[-1].upper()) == gold
    return False


def extract_python_code(completion: str) -> str:
    """Extract executable Python code from a model completion."""
    text = strip_thinking(completion)
    blocks = _CODE_FENCE_RE.findall(text)
    if blocks:
        # Prefer the last non-empty fenced Python block containing a def/class/return
        for blk in reversed(blocks):
            if blk.strip() and ("def " in blk or "return " in blk or "class " in blk):
                return blk.strip()
        return blocks[-1].strip()
    return text.strip()


def grade_code_answer(completion: str, target: str, timeout_sec: float = 3.0) -> bool:
    """Deterministically execute generated Python code against unit tests in an isolated subprocess."""
    if not completion or not target:
        return False
    try:
        spec = json.loads(target)
    except Exception:
        return False

    code = extract_python_code(completion)
    if not code:
        return False

    kind = spec.get("kind", "mbpp")
    if kind == "humaneval":
        prompt = str(spec.get("prompt", ""))
        entry_point = str(spec.get("entry_point", ""))
        test_code = str(spec.get("test_code", ""))
        if entry_point and re.search(rf"^\s*def\s+{re.escape(entry_point)}\b", code, re.MULTILINE):
            # Model emitted complete function definition; keep standard imports from prompt
            import_lines = [
                ln for ln in prompt.splitlines()
                if ln.startswith(("import ", "from "))
            ]
            prog = "\n".join(import_lines) + "\n\n" + code + "\n\n" + test_code + f"\ncheck({entry_point})\n"
        else:
            # Treat completion as indented function body continuation
            body_lines = code.splitlines()
            if body_lines and not body_lines[0].startswith((" ", "\t")):
                body_lines = ["    " + ln for ln in body_lines]
            prog = prompt + "\n" + "\n".join(body_lines) + "\n\n" + test_code + f"\ncheck({entry_point})\n"
    else:
        imports = "\n".join(spec.get("test_imports", []))
        setup = str(spec.get("test_setup_code", ""))
        tests = "\n".join(spec.get("test_list", []))
        prog = f"{imports}\n{code}\n\n{setup}\n{tests}\n"

    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(prog)
            tmp_path = tf.name
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0"}
        proc = subprocess.run(
            [sys.executable, "-I", tmp_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_sec,
            env=env,
        )
        return proc.returncode == 0
    except Exception:
        return False
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def grade_answer(completion: str, target: str, domain: str = "math") -> bool:
    if domain == "math":
        return grade_math_answer(completion, target)
    if domain == "mcq":
        return grade_mcq_answer(completion, target)
    if domain == "code":
        return grade_code_answer(completion, target)
    return grade_reasoning_answer(completion, target)
