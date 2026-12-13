"""Expression parser safety, spoken-math translation and exercise recognition
(valid, ambiguous and unsupported inputs)."""
import math

import pytest

from mathtoolbox.ai_input import UnsupportedInput, interpret, parse_expression, spoken_to_math, validate
from mathtoolbox.solver import solve


# ------------------------------------------------------------------ safe parser
@pytest.mark.parametrize("text,x,expected", [
    ("x^3 - x - 2", 2, 4),
    ("2x^2 + 3x", 1, 5),
    ("x²", 3, 9),
    ("x³ − 2x", 2, 4),
    ("sin(x) + cos(x)", 0, 1),
    ("e^x", 1, math.e),
    ("e^(2x)", 1, math.e ** 2),
    ("sqrt(x) * ln(x)", math.e, math.sqrt(math.e)),
    ("(x+1)(x-1)", 3, 8),
    ("3x(x+1)", 2, 18),
    ("π x", 1, math.pi),
    ("\\frac{1}{1+x^2}", 1, 0.5),
    ("x^3 - x = 2", 2, 4),
    ("4/(1+x^2)", 0, 4),
])
def test_parse_valid(text, x, expected):
    assert parse_expression(text)(x) == pytest.approx(expected)


@pytest.mark.parametrize("bad", [
    "__import__('os').system('ls')",
    "os.system('rm -rf /')",
    "open('/etc/passwd').read()",
    "x.__class__",
    "[x for x in range(10)]",
    "lambda: 1",
    "eval('1')",
    "x if x else 1",
    "9**9**9**9",
    "x ** 1000",
    "'abc'",
    "foo(x)",
    "z + 1",
    "",
    "x" * 400,
    "sin(x, 2)",
])
def test_parse_rejects_unsafe_or_unsupported(bad):
    with pytest.raises(UnsupportedInput):
        parse_expression(bad)


def test_two_variable_expression_and_derivative():
    g = parse_expression("x + y", ("x", "y"))
    assert g(1, 2) == 3
    d = parse_expression("x^3 - x - 2").derivative()
    assert d(2) == pytest.approx(11)
    assert parse_expression("x^2").latex() == "x^{2}"


# ------------------------------------------------------------------ spoken math
@pytest.mark.parametrize("spoken,expected", [
    ("x cubed minus x minus two", "x^3 - x - 2"),
    ("x squared plus three x", "x^2 + 3 x"),
    ("tolerance zero point zero zero one", "tolerance 0.001"),
    ("twenty five times x", "25 * x"),
    ("sine of x", "sin x"),
    ("e to the x", "e^ x"),
    ("x to the power of four", "x ^ 4"),
    ("y of zero equals one", "y(0) = 1"),
])
def test_spoken_to_math(spoken, expected):
    assert spoken_to_math(spoken) == expected


def test_doc_voice_example():
    ex = interpret("Use bisection for x cubed minus x minus two, between one and two, tolerance 0.001.", spoken=True)
    assert (ex.method, ex.expression, ex.a, ex.b, ex.tol) == ("bisection", "x^3 - x - 2", 1, 2, 0.001)
    sol = solve(ex)
    assert abs(sol.value - 1.5213797) < 1e-3


def test_ambiguous_spoken_input_flagged():
    ex = interpret("use newton for sine of x squared starting at one", spoken=True)
    assert any("sin(x^2)" in n for n in ex.notes)
    ex = interpret("bisection for e to the x plus one between zero and one", spoken=True)
    assert any("ambiguous" in n for n in ex.notes)


# ------------------------------------------------------------------ recognition
@pytest.mark.parametrize("text,method,expected", [
    ("∫₀² x² dx  Simpson's 1/3, n = 4", "simpson13", 8 / 3),
    ("\\int_{0}^{1} e^{x} dx, Simpson n = 8", "simpson13", math.e - 1),
    ("integral of x^2 dx from 0 to 2 with the trapezoidal rule, n = 100", "trapezoidal", 8 / 3),
    ("Newton-Raphson f(x) = cos(x) - x, x0 = 1, tol = 1e-10", "newton", 0.7390851332151607),
    ("Use the secant method for e^x - 3x with x0 = 0 and x1 = 1", "secant", 0.6190612867359452),
    ("Find the root of x^2 - 2 on [1, 2] using regula falsi tol 1e-9", "false_position", math.sqrt(2)),
    ("Lagrange x = [1, 2, 4], y = [1, 4, 16], estimate f(3)", "lagrange", 9),
    ("RK4 y' = x + y, y(0) = 1, h = 0.1, find y(0.5)", "rk4", 2 * math.exp(0.5) - 1.5),
])
def test_interpret_and_solve(text, method, expected):
    ex = interpret(text)
    assert ex.method == method
    assert solve(ex).value == pytest.approx(expected, abs=1e-3)


def test_linear_system_from_equations():
    ex = interpret("Solve 2x + y - z = 8, -3x - y + 2z = -11, -2x + y + 2z = -3")
    assert ex.method == "gauss" and ex.method_suggested
    assert ex.matrix == [[2, 1, -1], [-3, -1, 2], [-2, 1, 2]] and ex.rhs == [8, -11, -3]
    assert list(solve(ex).value) == pytest.approx([2, 3, -1])


def test_matrix_layouts():
    ex = interpret("A = [[4,-1,0],[-1,4,-1],[0,-1,4]], b = [15,10,10] Jacobi")
    assert ex.method == "jacobi" and len(ex.matrix) == 3
    ex = interpret("Gaussian elimination [[1, 1, 3], [1, -1, 1]]")  # augmented
    assert ex.rhs == [3, 1]
    assert list(solve(ex).value) == pytest.approx([2, 1])
    ex = interpret("LU [2 1 | 3; 1 3 | 5]")
    assert ex.matrix == [[2, 1], [1, 3]] and ex.rhs == [3, 5]


def test_method_suggestion_is_explained_and_overridable():
    ex = interpret("f(x) = x^3 - x - 2 between 1 and 2")
    assert ex.method == "bisection" and ex.method_suggested and "interval" in ex.suggestion_reason
    ex.method = "false_position"
    assert solve(ex).value == pytest.approx(1.5213797, abs=1e-5)
    ex = interpret("∫_0^1 x^2 dx, n = 5")
    assert ex.method == "trapezoidal" and "odd" in ex.suggestion_reason


# ------------------------------------------------------------------ validation
def test_validation_catches_prerequisites():
    rep = validate(interpret("bisection for x^2 + 1 between -1 and 1"))
    assert not rep.ok and "sign change" in rep.errors[0]
    rep = validate(interpret("∫_0^1 x^2 dx Simpson 1/3 n = 3"))
    assert any("even" in e for e in rep.errors)
    rep = validate(interpret("Use bisection for x^3 - 2"))
    assert set(rep.missing) == {"a", "b"}
    rep = validate(interpret("Gauss A = [[1,2],[3,4]], b = [1,2,3]"))
    assert any("b has 3" in e for e in rep.errors)
    rep = validate(interpret("Newton for x^2 + 1, x0 = 0"))
    assert any("f'(x0) = 0" in e for e in rep.errors)


def test_unsupported_input_is_clear():
    ex = interpret("Shopping list: milk, eggs, bread")
    rep = validate(ex)
    assert ex.method is None and not rep.ok
    ex = interpret("bisection for __import__('os') between 1 and 2")
    assert not validate(ex).ok
