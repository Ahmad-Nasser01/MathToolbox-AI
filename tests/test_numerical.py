"""Numerical methods vs known answers and independent references (numpy/scipy)."""
import math

import numpy as np
import pytest
from scipy import integrate as sint
from scipy import optimize

from mathtoolbox import errors, integrate, interp, linear, ode, roots
from mathtoolbox.result import NumericalError

f = lambda x: x ** 3 - x - 2  # noqa: E731
ROOT = optimize.brentq(f, 1, 2)


# ------------------------------------------------------------------ roots
@pytest.mark.parametrize("tol", [1e-3, 1e-6, 1e-10])
def test_bisection_meets_tolerance(tol):
    sol = roots.bisection(f, 1, 2, tol)
    assert abs(sol.value - ROOT) <= tol
    assert sol.converged


def test_bisection_iteration_count_matches_theory():
    # after k halvings the error bound is (b-a)/2^k, so k = ceil(log2((b-a)/tol)) suffices
    sol = roots.bisection(f, 1, 2, 1e-3)
    assert sol.iterations <= math.ceil(math.log2(1 / 1e-3))


def test_bisection_requires_sign_change():
    with pytest.raises(NumericalError, match="sign change"):
        roots.bisection(f, 2, 3)


def test_bisection_bad_interval():
    with pytest.raises(NumericalError):
        roots.bisection(f, 2, 1)


def test_bisection_exact_root_at_endpoint():
    assert roots.bisection(lambda x: x - 1, 1, 2).value == 1


def test_newton_quadratic_convergence():
    sol = roots.newton(lambda x: x * x - 2, 1.0, lambda x: 2 * x, tol=1e-14)
    assert sol.value == pytest.approx(math.sqrt(2), abs=1e-14)
    assert sol.extra["order"] == pytest.approx(2, abs=0.3)


def test_newton_numeric_derivative_warning():
    sol = roots.newton(lambda x: math.cos(x) - x, 1.0)
    assert sol.value == pytest.approx(0.7390851332151607, abs=1e-9)
    assert any("derivative" in w for w in sol.warnings)


def test_newton_zero_derivative():
    with pytest.raises(NumericalError):
        roots.newton(lambda x: x * x + 1, 0.0, lambda x: 2 * x)


def test_secant_and_false_position():
    assert roots.secant(f, 1, 2, 1e-12).value == pytest.approx(ROOT, abs=1e-10)
    assert roots.false_position(f, 1, 2, 1e-12).value == pytest.approx(ROOT, abs=1e-9)


def test_fixed_point():
    sol = roots.fixed_point(math.cos, 1.0, 1e-12)
    assert sol.value == pytest.approx(0.7390851332151607, abs=1e-10)


def test_fixed_point_divergence_reported():
    sol = roots.fixed_point(lambda x: 2 * x + 1, 1.0, max_iter=200)
    assert not sol.converged


# ------------------------------------------------------------------ linear
A = [[2, 1, -1], [-3, -1, 2], [-2, 1, 2]]
B = [8, -11, -3]


def test_gaussian_elimination_known_answer():
    sol = linear.gaussian_elimination(A, B)
    assert np.allclose(sol.value, [2, 3, -1])
    assert sol.extra["determinant"] == pytest.approx(np.linalg.det(A))


def test_pivoting_needed():
    M = [[0, 1], [1, 1]]
    assert np.allclose(linear.gaussian_elimination(M, [1, 2]).value, [1, 1])
    with pytest.raises(NumericalError):
        linear.gaussian_elimination(M, [1, 2], pivoting=False)


@pytest.mark.parametrize("seed", range(5))
def test_random_systems_vs_numpy(seed):
    rng = np.random.default_rng(seed)
    M = rng.normal(size=(6, 6))
    b = rng.normal(size=6)
    ref = np.linalg.solve(M, b)
    assert np.allclose(linear.gaussian_elimination(M, b).value, ref)
    assert np.allclose(linear.lu_solve(M, b).value, ref)
    assert linear.determinant(M) == pytest.approx(np.linalg.det(M))
    assert np.allclose(linear.inverse(M), np.linalg.inv(M))


def test_lu_factors():
    P, L, U = linear.lu_decomposition(A)
    assert np.allclose(P @ np.array(A, float), L @ U)


def test_singular_and_shape_errors():
    with pytest.raises(NumericalError):
        linear.gaussian_elimination([[1, 2], [2, 4]], [1, 2])
    with pytest.raises(NumericalError):
        linear.gaussian_elimination([[1, 2, 3], [4, 5, 6]], [1, 2])
    with pytest.raises(NumericalError):
        linear.gaussian_elimination([[1, 2], [3, 4]], [1, 2, 3])


def test_iterative_methods():
    M = [[4, -1, 0], [-1, 4, -1], [0, -1, 4]]
    b = [15, 10, 10]
    ref = np.linalg.solve(M, b)
    j, gs = linear.jacobi(M, b, tol=1e-12), linear.gauss_seidel(M, b, tol=1e-12)
    assert np.allclose(j.value, ref) and np.allclose(gs.value, ref)
    assert gs.iterations < j.iterations  # Gauss-Seidel converges faster
    assert not j.warnings


def test_matrix_ops():
    X = np.arange(6).reshape(2, 3)
    Y = np.arange(12).reshape(3, 4)
    assert np.allclose(linear.mat_mul(X, Y), X @ Y)
    assert np.allclose(linear.transpose(X), X.T)
    assert linear.condition_number(np.eye(3)) == pytest.approx(1)


# ------------------------------------------------------------------ interpolation
def test_lagrange_reproduces_polynomial():
    xs = [0, 1, 2, 3]
    ys = [x ** 3 - 2 * x for x in xs]
    assert interp.lagrange(xs, ys, 1.5).value == pytest.approx(1.5 ** 3 - 3)


def test_newton_divided_matches_lagrange():
    xs, ys = [1, 2, 4, 5], [1, 4, 16, 25]
    nd = interp.newton_divided(xs, ys, 3)
    assert nd.value == pytest.approx(9)
    assert nd.value == pytest.approx(interp.lagrange(xs, ys, 3).value)


def test_newton_forward_and_errors():
    assert interp.newton_forward([0, 1, 2, 3], [1, 2, 5, 10], 1.5).value == pytest.approx(3.25)
    with pytest.raises(NumericalError):
        interp.lagrange([1, 1], [2, 3], 0)
    with pytest.raises(NumericalError):
        interp.newton_forward([0, 1, 3], [0, 1, 9], 2)


def test_least_squares_vs_polyfit():
    xs = np.linspace(0, 5, 12)
    ys = 3 * xs + 1 + np.sin(5 * xs) * 0.1
    sol = interp.least_squares(xs, ys, 2)
    assert np.allclose(sol.value[::-1], np.polyfit(xs, ys, 2))


# ------------------------------------------------------------------ integration
def test_simpson_exact_for_cubics():
    assert integrate.simpson_13(lambda x: x ** 3 + x ** 2, 0, 2, 2).value == pytest.approx(4 + 8 / 3)


def test_doc_example_simpson():
    sol = integrate.simpson_13(lambda x: x * x, 0, 2, 4, exact=8 / 3)
    assert sol.value == pytest.approx(8 / 3)
    assert [r["weight"] for r in sol.table] == [1, 4, 2, 4, 1]


def test_simpson_odd_n_rejected():
    with pytest.raises(NumericalError, match="even"):
        integrate.simpson_13(math.sin, 0, 1, 3)
    with pytest.raises(NumericalError):
        integrate.simpson_38(math.sin, 0, 1, 4)


@pytest.mark.parametrize("fn", [integrate.trapezoidal, integrate.simpson_13, integrate.midpoint])
def test_integration_vs_scipy(fn):
    ref = sint.quad(math.exp, 0, 1)[0]
    assert fn(math.exp, 0, 1, 64).value == pytest.approx(ref, rel=1e-4)


def test_simpson38_and_romberg():
    ref = sint.quad(lambda x: 1 / (1 + x * x), 0, 1)[0]
    assert integrate.simpson_38(lambda x: 1 / (1 + x * x), 0, 1, 9).value == pytest.approx(ref, abs=1e-6)
    assert integrate.romberg(lambda x: 1 / (1 + x * x), 0, 1, 6).value == pytest.approx(ref, abs=1e-10)


def test_integration_orders():
    exact = math.e - 1
    hs, et, es = [], [], []
    for n in (4, 8, 16, 32, 64):
        hs.append(1 / n)
        et.append(abs(integrate.trapezoidal(math.exp, 0, 1, n).value - exact))
        es.append(abs(integrate.simpson_13(math.exp, 0, 1, n).value - exact))
    assert errors.observed_order(hs, et) == pytest.approx(2, abs=0.1)
    assert errors.observed_order(hs, es) == pytest.approx(4, abs=0.2)


def test_finite_differences():
    x = 1.0
    assert integrate.central_difference(math.sin, x, 1e-4) == pytest.approx(math.cos(x), abs=1e-8)
    assert integrate.forward_difference(math.sin, x, 1e-6) == pytest.approx(math.cos(x), abs=1e-5)
    assert integrate.backward_difference(math.sin, x, 1e-6) == pytest.approx(math.cos(x), abs=1e-5)
    assert integrate.second_derivative(math.sin, x, 1e-3) == pytest.approx(-math.sin(x), abs=1e-5)
    sol = integrate.differentiate(math.exp, 0.0, 0.1, exact=1.0)
    assert sol.table[-1]["abs error"] < sol.table[2]["abs error"] < sol.table[0]["abs error"]


# ------------------------------------------------------------------ ODEs
F = lambda x, y: x + y  # noqa: E731
EXACT = lambda x: 2 * math.exp(x) - x - 1  # noqa: E731


@pytest.mark.parametrize("method,order", [(ode.euler, 1), (ode.heun, 2), (ode.rk4, 4)])
def test_ode_orders(method, order):
    hs, errs = [], []
    for n in (10, 20, 40, 80):
        hs.append(1 / n)
        errs.append(abs(method(F, 0, 1, 1, n=n).value - EXACT(1)))
    assert errors.observed_order(hs, errs) == pytest.approx(order, abs=0.15)


def test_rk4_vs_scipy():
    ref = sint.solve_ivp(F, (0, 0.5), [1], rtol=1e-12, atol=1e-12).y[0, -1]
    sol = ode.rk4(F, 0, 1, 0.5, h=0.1, exact=EXACT)
    assert sol.value == pytest.approx(ref, abs=1e-5)
    assert sol.table[-1]["abs error"] < 1e-5


def test_ode_requires_step():
    with pytest.raises(NumericalError):
        ode.euler(F, 0, 1, 1)


# ------------------------------------------------------------------ error helpers
def test_error_helpers():
    assert errors.absolute_error(1, 1.1) == pytest.approx(0.1)
    assert errors.relative_error(2, 2.2) == pytest.approx(0.1)
    assert errors.significant_digits(math.pi, 3.14159) >= 5
    with pytest.raises(ValueError):
        errors.relative_error(0, 1)
