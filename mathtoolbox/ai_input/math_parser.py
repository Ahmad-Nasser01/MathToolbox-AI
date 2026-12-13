"""Safe math-expression parsing and rule-based exercise recognition.

Security model
--------------
Text coming from OCR, speech-to-text, an LLM or the user is *untrusted*.  It is
never passed to ``eval``/``exec``/``sympy.sympify``.  Instead it is normalised,
parsed with :func:`ast.parse` (which only builds a syntax tree, it runs nothing)
and every node is checked against a small whitelist: numbers, the allowed
variable names, + - * / ** and calls to a fixed set of math functions.  The
accepted tree is then evaluated by our own tiny interpreter, and converted to a
SymPy expression node-by-node for display / symbolic derivatives.
"""
from __future__ import annotations

import ast
import math
import re
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import sympy as sp


class UnsupportedInput(ValueError):
    """Raised for anything outside the supported grammar."""


# ----------------------------------------------------------------------------- grammar
FUNCTIONS: Dict[str, Callable] = {
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan,
    "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh,
    "exp": math.exp, "log": math.log, "ln": math.log, "log10": math.log10,
    "sqrt": math.sqrt, "abs": abs,
}
SYMPY_FUNCTIONS = {
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "asin": sp.asin, "acos": sp.acos, "atan": sp.atan,
    "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh, "exp": sp.exp, "log": sp.log, "ln": sp.log,
    "log10": lambda a: sp.log(a, 10), "sqrt": sp.sqrt, "abs": sp.Abs,
}
CONSTANTS = {"pi": math.pi, "e": math.e}
SYMPY_CONSTANTS = {"pi": sp.pi, "e": sp.E}
MAX_EXPR_LENGTH = 300
MAX_POWER = 100

_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
_SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")


def normalize_expression(text: str) -> str:
    """Turn common printed / OCR / LaTeX spellings into Python-like syntax."""
    s = text.strip()
    s = re.sub(r"\\left|\\right|\\,|\\;|\\!", "", s)
    s = re.sub(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"((\1)/(\2))", s)
    s = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"sqrt(\1)", s)
    s = re.sub(r"\\(sin|cos|tan|exp|ln|log|pi|sqrt)", r"\1", s)
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("{", "(").replace("}", ")")
    # unicode operators / symbols
    for a, b in {"−": "-", "–": "-", "—": "-", "×": "*", "·": "*", "∙": "*", "÷": "/", "π": "pi",
                 "√": "sqrt", "²": "^2", "³": "^3", "‐": "-"}.items():
        s = s.replace(a, b)
    # remaining superscript digits, e.g. x⁴ -> x^4
    s = re.sub(r"([⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+)", lambda m: "^" + m.group(1).translate(_SUPERSCRIPTS), s)
    s = s.translate(_SUBSCRIPTS)
    s = s.replace("^", "**")
    s = re.sub(r"\be\s*\*\*\s*\(", "exp(", s)  # e**(x) -> exp(x)
    s = re.sub(r"\be\s*\*\*\s*([A-Za-z0-9.]+)", r"exp(\1)", s)
    s = re.sub(r"sqrt\s*([A-Za-z0-9.]+)(?!\s*\()", r"sqrt(\1)", s)  # sqrt x -> sqrt(x)
    s = _implicit_multiplication(s)
    return s.strip()


def _implicit_multiplication(s: str) -> str:
    funcs = "|".join(sorted(FUNCTIONS, key=len, reverse=True))
    # protect function names
    s = re.sub(rf"\b({funcs})\s*\(", lambda m: f"@{m.group(1)}@(", s)
    s = re.sub(r"(\d)\s*([A-Za-z(@])", r"\1*\2", s)  # 2x, 2(x), 3sin
    s = re.sub(r"\)\s*([A-Za-z0-9(@])", r")*\1", s)  # (x+1)(x-1), (x)2
    s = re.sub(r"\b([xyt])\s*\(", r"\1*(", s)  # x(x+1)
    s = re.sub(r"\b([xyt])([xyt])\b", r"\1*\2", s)  # xy
    s = re.sub(r"\b(pi|e|x|y|t)\s+(?=(?:pi|x|y|t)\b|[(@])", r"\1*", s)  # pi x, x (x+1)
    s = re.sub(r"@(\w+)@\(", r"\1(", s)
    return s


# ----------------------------------------------------------------------------- safe AST
_ALLOWED_BINOPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
                   ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b,
                   ast.Pow: lambda a, b: a ** b}


def _check(node: ast.AST, variables: Sequence[str]):
    if isinstance(node, ast.Expression):
        return _check(node.body, variables)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise UnsupportedInput(f"Only numbers are allowed as constants (got {node.value!r}).")
        return
    if isinstance(node, ast.Name):
        if node.id not in variables and node.id not in CONSTANTS:
            raise UnsupportedInput(
                f"Unknown symbol '{node.id}'. Allowed variables: {', '.join(variables)}; constants: pi, e.")
        return
    if isinstance(node, ast.BinOp):
        if type(node.op) not in _ALLOWED_BINOPS:
            raise UnsupportedInput(f"Operator {type(node.op).__name__} is not supported.")
        _check(node.left, variables)
        _check(node.right, variables)
        if isinstance(node.op, ast.Pow):
            # Exponents made only of numbers must be small: prevents power towers like 9**9**9**9
            # (which would hang exact SymPy arithmetic) from ever being evaluated.
            if not any(isinstance(n, ast.Name) and n.id not in CONSTANTS for n in ast.walk(node.right)):
                try:
                    exp_val = float(_evaluate(node.right, {}))
                except (OverflowError, ValueError, ZeroDivisionError):
                    raise UnsupportedInput("Exponent is too large or undefined.") from None
                if abs(exp_val) > MAX_POWER:
                    raise UnsupportedInput(f"Exponent larger than {MAX_POWER} is not allowed.")
        return
    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, (ast.UAdd, ast.USub)):
            raise UnsupportedInput("Only unary + and - are supported.")
        return _check(node.operand, variables)
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS:
            name = getattr(node.func, "id", "?")
            raise UnsupportedInput(f"Function '{name}' is not supported. Allowed: {', '.join(FUNCTIONS)}.")
        if node.keywords or len(node.args) != 1:
            raise UnsupportedInput(f"{node.func.id}() takes exactly one argument.")
        return _check(node.args[0], variables)
    raise UnsupportedInput(f"Unsupported syntax: {type(node).__name__}.")


def _evaluate(node: ast.AST, env: Dict[str, float]) -> float:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body, env)
    if isinstance(node, ast.Constant):
        return float(node.value)  # float arithmetic overflows instead of building huge ints
    if isinstance(node, ast.Name):
        return env[node.id] if node.id in env else CONSTANTS[node.id]
    if isinstance(node, ast.BinOp):
        return _ALLOWED_BINOPS[type(node.op)](_evaluate(node.left, env), _evaluate(node.right, env))
    if isinstance(node, ast.UnaryOp):
        v = _evaluate(node.operand, env)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.Call):
        return FUNCTIONS[node.func.id](_evaluate(node.args[0], env))
    raise UnsupportedInput("unreachable")


def _to_sympy(node: ast.AST, symbols: Dict[str, sp.Symbol]):
    if isinstance(node, ast.Expression):
        return _to_sympy(node.body, symbols)
    if isinstance(node, ast.Constant):
        return sp.nsimplify(node.value) if isinstance(node.value, float) else sp.Integer(node.value)
    if isinstance(node, ast.Name):
        return symbols[node.id] if node.id in symbols else SYMPY_CONSTANTS[node.id]
    if isinstance(node, ast.BinOp):
        a, b = _to_sympy(node.left, symbols), _to_sympy(node.right, symbols)
        return _ALLOWED_BINOPS[type(node.op)](a, b)
    if isinstance(node, ast.UnaryOp):
        v = _to_sympy(node.operand, symbols)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.Call):
        return SYMPY_FUNCTIONS[node.func.id](_to_sympy(node.args[0], symbols))
    raise UnsupportedInput("unreachable")


@dataclass
class ParsedExpression:
    source: str
    normalized: str
    variables: tuple
    tree: ast.Expression = field(repr=False)

    def __call__(self, *args: float) -> float:
        return _evaluate(self.tree, dict(zip(self.variables, args)))

    @property
    def sympy(self):
        return _to_sympy(self.tree, {v: sp.Symbol(v) for v in self.variables})

    def derivative(self, var: Optional[str] = None) -> "ParsedExpression":
        """Symbolic derivative, re-parsed through the same safe pipeline."""
        var = var or self.variables[0]
        d = sp.diff(self.sympy, sp.Symbol(var))
        return parse_expression(sp.sstr(d), self.variables)

    def pretty(self) -> str:
        return sp.sstr(self.sympy).replace("**", "^")

    def latex(self) -> str:
        return sp.latex(self.sympy)


def parse_expression(text: str, variables: Sequence[str] = ("x",)) -> ParsedExpression:
    """Safely parse ``text`` into a callable expression of ``variables``."""
    if not text or not text.strip():
        raise UnsupportedInput("Empty expression.")
    if len(text) > MAX_EXPR_LENGTH:
        raise UnsupportedInput(f"Expression longer than {MAX_EXPR_LENGTH} characters.")
    norm = normalize_expression(text)
    if "=" in norm:
        lhs, rhs = norm.split("=", 1)
        norm = f"({lhs}) - ({rhs})" if rhs.strip() not in ("0", "") else lhs
    try:
        tree = ast.parse(norm, mode="eval")
    except SyntaxError as exc:
        raise UnsupportedInput(f"Could not parse '{text}' (normalized: '{norm}'): {exc.msg}.") from None
    _check(tree, variables)
    return ParsedExpression(text, norm, tuple(variables), tree)


# ----------------------------------------------------------------------------- spoken math
_UNITS = {"zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
          "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
          "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
         "ninety": 90}
_ORDINAL_POW = {"squared": "^2", "cubed": "^3", "to the fourth": "^4", "to the fifth": "^5"}


def _words_to_numbers(text: str) -> str:
    """'zero point zero zero one' -> '0.001', 'twenty five' -> '25', 'one hundred' -> '100'."""
    tokens = re.findall(r"[A-Za-z]+|[^A-Za-z]+", text)
    out, i = [], 0
    number_words = set(_UNITS) | set(_TENS) | {"hundred", "thousand", "point"}

    def is_num(t):
        return t.lower() in number_words or re.fullmatch(r"\d+(\.\d+)?", t.strip() or "x")

    while i < len(tokens):
        t = tokens[i]
        if t.lower() in (set(_UNITS) | set(_TENS)) and not (t.lower() == "oh" and not out):
            # collect a run of number words (spaces between them allowed)
            run, j = [], i
            while j < len(tokens):
                tj = tokens[j]
                if tj.lower() in number_words:
                    run.append(tj.lower())
                    j += 1
                elif tj.strip() == "" and j + 1 < len(tokens) and tokens[j + 1].lower() in number_words:
                    j += 1
                else:
                    break
            while run and run[-1] == "point":  # dangling "point" is not part of the number
                run.pop()
                j -= 2
            out.append(_run_to_number(run))
            i = j
            continue
        out.append(t)
        i += 1
    return "".join(out)


def _run_to_number(run: List[str]) -> str:
    if "point" in run:
        k = run.index("point")
        whole = _run_to_number(run[:k]) if k else "0"
        frac = "".join(str(_UNITS[w]) for w in run[k + 1:] if w in _UNITS and _UNITS[w] < 10)
        return f"{whole}.{frac}" if frac else whole
    total, cur = 0, 0
    for w in run:
        if w in _UNITS:
            cur += _UNITS[w]
        elif w in _TENS:
            cur += _TENS[w]
        elif w == "hundred":
            cur = max(cur, 1) * 100
        elif w == "thousand":
            total += max(cur, 1) * 1000
            cur = 0
    return str(total + cur)


SPOKEN_PHRASES = [
    (r"\bnegative\b", "-"),
    (r"\bminus\b", "-"),
    (r"\bplus\b", "+"),
    (r"\b(times|multiplied by)\b", "*"),
    (r"\b(divided by|over)\b", "/"),
    (r"\bto the power of\b", "^"),
    (r"\braised to(?: the power)?(?: of)?\b", "^"),
    (r"\bto the\s+(\d+)(?:st|nd|rd|th)?(?: power)?\b", r"^\1"),
    (r"\bsquare root of\b", "sqrt "),
    (r"\b(natural log|natural logarithm|ln) of\b", "ln "),
    (r"\b(log|logarithm) of\b", "log "),
    (r"\b(sine|sin) of\b", "sin "),
    (r"\b(cosine|cos) of\b", "cos "),
    (r"\b(tangent|tan) of\b", "tan "),
    (r"\bsine\b", "sin"), (r"\bcosine\b", "cos"), (r"\btangent\b", "tan"),
    (r"\be to the\b", "e^"),
    (r"\bexponential of\b", "exp "),
    (r"\bopen (paren|parenthesis|bracket)\b", "("),
    (r"\bclose (paren|parenthesis|bracket)\b", ")"),
    (r"\bequals?\b|\bis equal to\b", "="),
]


def spoken_to_math(text: str) -> str:
    """Translate a transcript of spoken mathematics into symbolic text.

    'x cubed minus x minus two' -> 'x^3 - x - 2'.
    Words that are not math (method names, 'between', 'tolerance', ...) are kept.
    """
    s = " " + text.lower() + " "
    s = s.replace("-", " - ") if re.search(r"[a-z]-[a-z]", s) is None else s
    for k, v in _ORDINAL_POW.items():
        s = re.sub(rf"\s+{k}\b", v, s)
    s = _words_to_numbers(s)
    for pat, rep in SPOKEN_PHRASES:
        s = re.sub(pat, rep, s)
    s = re.sub(r"\bx\s+to\s+(\d+)", r"x^\1", s)
    s = re.sub(r"\b([fgy])\s+of\s+(-?\s*[\d.]+|x)\b", lambda m: f"{m.group(1)}({m.group(2).replace(' ', '')})", s)
    s = re.sub(r"\by\s+prime\b|\bdy\s+(?:by|over|/)\s+dx\b", "y'", s)
    s = re.sub(r"\b1-third\b|\bone-third\b", "1/3", s)
    s = re.sub(r"(\d)\s*e\s*-\s*(\d)", r"\1e-\2", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


# ----------------------------------------------------------------------------- exercises
METHODS = {
    # key: (display name, category)
    "bisection": ("Bisection", "root"),
    "false_position": ("False position (regula falsi)", "root"),
    "newton": ("Newton-Raphson", "root"),
    "secant": ("Secant", "root"),
    "fixed_point": ("Fixed-point iteration", "root"),
    "trapezoidal": ("Trapezoidal rule", "integral"),
    "simpson13": ("Simpson's 1/3 rule", "integral"),
    "simpson38": ("Simpson's 3/8 rule", "integral"),
    "midpoint": ("Midpoint rule", "integral"),
    "romberg": ("Romberg integration", "integral"),
    "gauss": ("Gaussian elimination", "linear"),
    "lu": ("LU decomposition", "linear"),
    "jacobi": ("Jacobi iteration", "linear"),
    "gauss_seidel": ("Gauss-Seidel iteration", "linear"),
    "lagrange": ("Lagrange interpolation", "interp"),
    "newton_divided": ("Newton divided differences", "interp"),
    "least_squares": ("Least squares fit", "interp"),
    "euler": ("Euler's method", "ode"),
    "heun": ("Heun's method (RK2)", "ode"),
    "rk4": ("Runge-Kutta 4", "ode"),
    "derivative": ("Finite-difference derivative", "diff"),
}

_METHOD_PATTERNS = [
    ("gauss_seidel", r"gauss[\s-]*seidel"),
    ("false_position", r"false[\s-]*position|regula[\s-]*falsi"),
    ("newton_divided", r"divided[\s-]*difference|newton(?:'s)?\s+interpolat"),
    ("simpson38", r"simpson'?s?\s*(?:3\s*/\s*8|three[\s-]*eighths?)"),
    ("simpson13", r"simpson'?s?\s*(?:1\s*/\s*3|one[\s-]*third)?"),
    ("trapezoidal", r"trapezoid(?:al)?|trapezium"),
    ("romberg", r"romberg"),
    ("midpoint", r"midpoint\s+rule"),
    ("bisection", r"bisect(?:ion)?|by\s+halving|interval\s+halving"),
    ("secant", r"secant"),
    ("fixed_point", r"fixed[\s-]*point"),
    ("newton", r"newton(?:[\s-]*raphson)?|newton's"),
    ("lu", r"\blu\b|l\s*u\s+decomposition|lu\s*factori"),
    ("jacobi", r"jacobi"),
    ("gauss", r"gauss(?:ian)?(?:\s+elimination)?"),
    ("lagrange", r"lagrange"),
    ("least_squares", r"least[\s-]*squares?|regression|best[\s-]*fit"),
    ("rk4", r"runge[\s-]*kutta|\brk\s*4\b|rk4"),
    ("heun", r"heun|improved\s+euler|modified\s+euler"),
    ("euler", r"euler"),
    ("derivative", r"finite[\s-]*difference|central\s+difference|derivative\s+at|differentiat"),
]

NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


@dataclass
class Exercise:
    """Structured, editable interpretation of an exercise."""

    method: Optional[str] = None
    expression: Optional[str] = None  # f(x), g(x), integrand, or f(x, y) for ODEs
    a: Optional[float] = None
    b: Optional[float] = None
    x0: Optional[float] = None
    x1: Optional[float] = None
    tol: Optional[float] = None
    n: Optional[int] = None
    h: Optional[float] = None
    y0: Optional[float] = None
    x_end: Optional[float] = None
    eval_at: Optional[float] = None
    matrix: Optional[List[List[float]]] = None
    rhs: Optional[List[float]] = None
    xs: Optional[List[float]] = None
    ys: Optional[List[float]] = None
    source_text: str = ""
    normalized_text: str = ""
    method_suggested: bool = False
    suggestion_reason: str = ""
    notes: List[str] = field(default_factory=list)

    @property
    def category(self) -> Optional[str]:
        return METHODS[self.method][1] if self.method in METHODS else None

    def to_dict(self):
        return asdict(self)


def _f(s: str) -> float:
    return float(s)


def _find(pattern: str, text: str, flags=re.I):
    m = re.search(pattern, text, flags)
    return m


def detect_method(text: str) -> Optional[str]:
    t = text.lower()
    for key, pat in _METHOD_PATTERNS:
        if re.search(pat, t):
            return key
    return None


def suggest_method(ex: Exercise) -> tuple:
    """Explainable rule-based suggestion: returns (method_key, reason)."""
    if ex.matrix is not None:
        from ..linear import is_diagonally_dominant

        try:
            if len(ex.matrix) >= 4 and is_diagonally_dominant(ex.matrix):
                return "gauss_seidel", "Large diagonally dominant system: Gauss-Seidel converges and is cheap per step."
        except Exception:
            pass
        return "gauss", "A linear system Ax=b was found: Gaussian elimination with partial pivoting is direct and robust."
    if ex.xs is not None and ex.ys is not None:
        if len(ex.xs) > 6:
            return "least_squares", "Many data points: a low-degree least-squares fit avoids Runge oscillation."
        return "newton_divided", "A small table of data points: Newton divided differences gives the interpolating polynomial."
    if ex.y0 is not None:
        return "rk4", "An initial value problem y'=f(x,y): RK4 is 4th-order accurate."
    if ex.category == "integral" or "integral" in ex.normalized_text or "∫" in ex.source_text:
        if ex.n is not None and ex.n % 2 == 1:
            return "trapezoidal", f"n = {ex.n} is odd, so Simpson's 1/3 is not applicable; using the trapezoidal rule."
        return "simpson13", "Definite integral with smooth integrand: Simpson's 1/3 rule has O(h^4) error."
    if ex.a is not None and ex.b is not None and ex.expression:
        return "bisection", "An interval [a, b] was given: bisection is guaranteed to converge if f changes sign."
    if ex.x0 is not None and ex.expression:
        return "newton", "A single initial guess was given: Newton-Raphson converges quadratically near a simple root."
    return None, "Not enough information to suggest a method."


def _extract_list(text: str, name: str) -> Optional[List[float]]:
    m = re.search(rf"\b{name}\s*[:=]\s*[\[(]([^\])]*)[\])]", text, re.I)
    if m:
        return [float(v) for v in re.findall(NUM, m.group(1))]
    return None


def _extract_matrix(text: str):
    """Supports  A = [[2,1],[1,3]], b = [3,5]   or   [2 1 | 3; 1 3 | 5]  or a system of equations."""
    m = re.search(r"\[\s*\[(.*?)\]\s*\]", text, re.S)
    if m:
        rows = re.findall(r"\[?([^\[\]]+)\]?", m.group(0)[1:-1])
        matrix = [[float(v) for v in re.findall(NUM, r)] for r in rows]
        matrix = [r for r in matrix if r]
        rhs = _extract_list(text, "b")
        if rhs is None and all(len(r) == len(matrix) + 1 for r in matrix):  # augmented matrix
            rhs = [r[-1] for r in matrix]
            matrix = [r[:-1] for r in matrix]
        return matrix, rhs
    m = re.search(r"\[([^\[\]]*\|[^\[\]]*)\]", text)
    if m:
        matrix, rhs = [], []
        for row in re.split(r";|\n", m.group(1)):
            if "|" in row:
                left, right = row.split("|", 1)
                matrix.append([float(v) for v in re.findall(NUM, left)])
                rhs.append(float(re.findall(NUM, right)[0]))
        return matrix, rhs
    return _extract_linear_system(text)


def _extract_linear_system(text: str):
    """Parse '2x + y - z = 8, -3x - y + 2z = -11, ...' using the safe parser."""
    var_order = ["x", "y", "z", "w"]
    candidates = re.findall(r"([0-9xyzw+\-*/.()\s]+=\s*" + NUM + ")", text.replace("−", "-"))
    eqs = [c.strip() for c in candidates if re.search(r"[xyzw]", c)]
    if len(eqs) < 2:
        return None, None
    used = [v for v in var_order if any(re.search(rf"\b\d*\.?\d*\s*\*?\s*{v}\b", e) or v in e for e in eqs)]
    if len(used) != len(eqs):
        return None, None
    matrix, rhs = [], []
    for e in eqs:
        lhs, r = e.split("=")
        expr = parse_expression(lhs, used).sympy.expand()
        row = [float(expr.coeff(sp.Symbol(v))) for v in used]
        const = float(expr.subs({sp.Symbol(v): 0 for v in used}))
        matrix.append(row)
        rhs.append(float(r) - const)
    return matrix, rhs


_FUNC_STOP = r"(?=\s*(?:,|;|\bfrom\b|\bbetween\b|\bon\b|\bin\b|\bover\b|\bwith\b|\busing\b|\bwhere\b|\bfor\b|\bstarting\b|\bwith\b|\btol|\bn\s*=|\bh\s*=|\bx0|\binitial|\bdx\b|\.\s|\.$|$))"


def _extract_expression(text: str, method: Optional[str]) -> Optional[str]:
    t = text
    pats = [
        r"(?:y'|dy/dx|y\s*prime)\s*=\s*(.+?)" + _FUNC_STOP,
        r"\b[fg]\s*\(\s*x\s*\)\s*=\s*(.+?)" + _FUNC_STOP,
        r"∫\s*(?:_?\(?\s*" + NUM + r"\s*\)?\s*\^?\s*\(?\s*" + NUM + r"\s*\)?)?\s*(.+?)\s*d\s*x",
        r"\\int\s*_\s*\(?\s*" + NUM + r"\s*\)?\s*\*\*\s*\(?\s*" + NUM + r"\s*\)?\s*(.+?)\s*d\s*x",
        r"\bint(?:egral)?\s*(?:of)?\s*(.+?)\s*d\s*x\b",
        r"\bintegrate\s+(.+?)" + _FUNC_STOP,
        r"\bintegral\s+of\s+(.+?)" + _FUNC_STOP,
        r"\bsolve\s+(.+?)\s*=\s*0",
        r"\broot\s+of\s+(.+?)" + _FUNC_STOP,
        r"\bfind\s+(?:a|the)\s+root\s+of\s+(.+?)" + _FUNC_STOP,
        r"([^,;:]*x[^,;:]*?)\s*=\s*0",
        r"\bfor\s+(.+?)" + _FUNC_STOP,
    ]
    for p in pats:
        m = re.search(p, t, re.I)
        if m:
            cand = m.group(1).strip().strip(",.;: ")
            cand = re.sub(r"^(?:the\s+)?(?:function|equation|f)\s+", "", cand, flags=re.I)
            cand = re.sub(r"^(?:solve|use|using)\s+", "", cand, flags=re.I)
            if re.fullmatch(r"[xy]\s*_?\s*\d|[ab]|tol|n|h", cand.strip(), re.I):
                continue  # an assignment like "x0 = 0", not the equation
            if re.search(r"[xy]", cand) or re.search(r"\d", cand):
                if re.search(r"[A-Za-z]{4,}", re.sub(r"sqrt|sinh|cosh|tanh|asin|acos|atan|log10|exp", "", cand)):
                    continue  # still contains plain words -> not a formula
                return cand
    return None


def interpret(text: str, spoken: bool = False) -> Exercise:
    """Rule-based recognition of an exercise from typed / OCR / transcribed text.

    Returns an :class:`Exercise` with whatever fields could be recognised.  Missing
    fields are left as ``None`` so the UI can ask the user for them.
    """
    ex = Exercise(source_text=text)
    t = spoken_to_math(text) if spoken else text
    t = t.replace("−", "-").replace("–", "-")
    # ∫₀² x² dx  ->  ∫_0^2 x² dx   (unicode sub/superscript limits)
    t = re.sub(r"\\int(?![a-z])", "∫", t)
    t = re.sub(r"∫\s*_\s*\{([^{}]*)\}\s*\^\s*\{([^{}]*)\}", r"∫_\1^\2 ", t)
    t = re.sub(r"∫\s*([₀₁₂₃₄₅₆₇₈₉.₋]+)\s*([⁰¹²³⁴⁵⁶⁷⁸⁹.⁻]+)",
               lambda m: f"∫_{m.group(1).translate(_SUBSCRIPTS).replace('₋', '-')}"
                         f"^{m.group(2).translate(_SUPERSCRIPTS)} ", t)
    t = re.sub(r"(\d),(\d{3})\b", r"\1\2", t) if not re.search(r"\[", t) else t
    ex.normalized_text = t
    low = t.lower()

    ex.method = detect_method(low)

    # tolerance
    m = _find(r"(?:tol(?:erance)?|eps(?:ilon)?|error|accuracy)\s*(?:of|=|:|<|is|to)?\s*(" + NUM + r"(?:\s*\*\s*10\s*\*\*\s*-?\d+)?|10\s*(?:\^|\*\*)\s*\(?-\d+\)?)", t)
    if m:
        ex.tol = _parse_number(m.group(1))
    # n subintervals
    m = _find(r"\bn\s*=\s*(\d+)", t) or _find(r"(\d+)\s*(?:sub)?(?:intervals|strips|panels|segments|subintervals)", t) \
        or _find(r"\bwith\s+(\d+)\s+(?:sub)?intervals", t)
    if m:
        ex.n = int(m.group(1))
    # step size
    m = _find(r"\bh\s*=\s*(" + NUM + ")", t) or _find(r"step\s*(?:size)?\s*(?:of|=)?\s*(" + NUM + ")", t)
    if m:
        ex.h = _f(m.group(1))
    # ODE initial condition y(x0) = y0, target y(x_end)
    m = _find(r"y\s*\(\s*(" + NUM + r")\s*\)\s*=\s*(" + NUM + ")", t)
    if m:
        ex.x0, ex.y0 = _f(m.group(1)), _f(m.group(2))
        m2 = re.search(r"(?:find|approximate|estimate|compute)\s+y\s*\(\s*(" + NUM + r")\s*\)", t, re.I) \
            or re.search(r"\b(?:to|until|at)\s*x\s*=\s*(" + NUM + ")", t, re.I)
        if m2:
            ex.x_end = _f(m2.group(1))
    # integral limits: ∫_0^2, \int_{0}^{2}, ∫₀², from 0 to 2
    m = _find(r"(?:∫|\\int)\s*_?\s*\(?\s*(" + NUM + r")\s*\)?\s*(?:\^|\*\*)\s*\(?\s*(" + NUM + r")\s*\)?", t)
    if m:
        ex.a, ex.b = _f(m.group(1)), _f(m.group(2))
    else:
        m = _find(r"∫\s*(" + NUM + r")\s+(" + NUM + r")", t.translate(_SUBSCRIPTS).translate(_SUPERSCRIPTS))
        if m:
            ex.a, ex.b = _f(m.group(1)), _f(m.group(2))
    if ex.a is None:
        m = _find(r"(?:from|between)\s*(?:x\s*=\s*)?(" + NUM + r")\s*(?:to|and|,)\s*(?:x\s*=\s*)?(" + NUM + ")", t) \
            or _find(r"(?:on|in|over)\s*(?:the\s+interval\s*)?[\[(]\s*(" + NUM + r")\s*,\s*(" + NUM + r")\s*[\])]", t) \
            or _find(r"\binterval\s*[\[(]?\s*(" + NUM + r")\s*,\s*(" + NUM + r")", t)
        if m:
            ex.a, ex.b = _f(m.group(1)), _f(m.group(2))
    m = _find(r"\ba\s*=\s*(" + NUM + r").{0,10}?\bb\s*=\s*(" + NUM + ")", t)
    if m and ex.a is None:
        ex.a, ex.b = _f(m.group(1)), _f(m.group(2))
    # initial guesses
    if ex.y0 is None:
        m = _find(r"\bx\s*_?\s*0\s*=\s*(" + NUM + ")", t) or _find(
            r"(?:initial\s+guess(?:es)?|starting\s+(?:at|from|point|value)|start\s+at)\s*(?:of|=|:|x\s*=)?\s*(" + NUM + ")", t)
        if m:
            ex.x0 = _f(m.group(1))
        m = _find(r"\bx\s*_?\s*1\s*=\s*(" + NUM + ")", t) or _find(
            r"initial\s+guesses\s*(?:of|=|:)?\s*" + NUM + r"\s*(?:and|,)\s*(" + NUM + ")", t)
        if m:
            ex.x1 = _f(m.group(1))
    # data points
    xs, ys = _extract_list(t, "x"), _extract_list(t, "y")
    if xs is None:
        pts = re.findall(r"\(\s*(" + NUM + r")\s*,\s*(" + NUM + r")\s*\)", t)
        if len(pts) >= 2 and ex.method in (None, "lagrange", "newton_divided", "least_squares"):
            xs, ys = [float(p[0]) for p in pts], [float(p[1]) for p in pts]
    if xs is not None and ys is not None:
        ex.xs, ex.ys = xs, ys
        m = _find(r"(?:at|estimate|evaluate|find)\s*(?:f\s*\(|p\s*\(|y\s*\(|x\s*=)\s*(" + NUM + ")", t)
        if m:
            ex.eval_at = _f(m.group(1))
    elif ex.category == "diff" or ex.method == "derivative":
        m = _find(r"\bat\s*x\s*=\s*(" + NUM + ")", t)
        if m:
            ex.eval_at = _f(m.group(1))
    # matrices / linear systems
    if ex.category in (None, "linear") and ex.xs is None:
        try:
            matrix, rhs = _extract_matrix(t)
        except (UnsupportedInput, ValueError, TypeError):
            matrix, rhs = None, None
        if matrix:
            ex.matrix, ex.rhs = matrix, rhs
    # expression
    if ex.matrix is None and ex.xs is None:
        ex.expression = _extract_expression(t, ex.method)
        if ex.expression:
            try:
                parse_expression(ex.expression, ("x", "y") if ex.y0 is not None else ("x",))
            except UnsupportedInput as exc:
                ex.notes.append(f"Recognised expression may be wrong: {exc}")
    # suggestion
    if ex.method is None:
        key, reason = suggest_method(ex)
        if key:
            ex.method, ex.method_suggested, ex.suggestion_reason = key, True, reason
    else:
        ex.suggestion_reason = "Method was named explicitly in the exercise."
    if spoken:
        ex.notes += ambiguity_warnings(text)
    return ex


def _parse_number(s: str) -> float:
    s = s.replace(" ", "")
    m = re.fullmatch(r"10(?:\^|\*\*)\(?(-\d+)\)?", s)
    if m:
        return 10.0 ** int(m.group(1))
    m = re.fullmatch(r"(" + NUM + r")\*10\*\*(-?\d+)", s)
    if m:
        return float(m.group(1)) * 10 ** int(m.group(2))
    return float(s)


AMBIGUOUS_SPOKEN = [
    (r"\bx\s+two\b|\bx\s+2\b", "'x two' could mean x^2 or 2x — please check the expression."),
    (r"\bover\b.*\bplus\b|\bover\b.*\bminus\b", "'over' with + or - is ambiguous about grouping (a/(b+c) vs a/b + c)."),
    (r"\bsquared\b.*\bplus\b.*\bsquared\b", None),
    (r"\bto the\b(?! power| \d)", "'to the' without a clear exponent — check the power."),
    (r"\b(e to the|exponential)\b.*\b(plus|minus|times)\b",
     "The extent of an exponent ('e to the x plus 1') is ambiguous: e^(x+1) or e^x + 1?"),
    (r"\b(sine|cosine|sin|cos|tan|log|ln)\s+(of\s+)?x\s+(squared|cubed)",
     "'sin x squared' may mean sin(x^2) or sin(x)^2 — please confirm."),
]


def ambiguity_warnings(transcript: str) -> List[str]:
    out = []
    low = transcript.lower()
    for pat, msg in AMBIGUOUS_SPOKEN:
        if msg and re.search(pat, low):
            out.append(msg)
    return out
