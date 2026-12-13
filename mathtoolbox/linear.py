"""Linear algebra: matrix operations, Gaussian elimination (partial pivoting),
LU decomposition, Jacobi and Gauss-Seidel iteration, determinant, inverse.

Only plain Python loops over numpy arrays are used for the algorithms; numpy
is used as a storage container (numpy.linalg is used in tests only)."""
from __future__ import annotations

import numpy as np

from .result import NumericalError, Solution


def _as_matrix(A) -> np.ndarray:
    A = np.array(A, dtype=float)
    if A.ndim != 2:
        raise NumericalError("Matrix must be two-dimensional.")
    return A


def _check_system(A, b):
    A = _as_matrix(A)
    b = np.array(b, dtype=float).reshape(-1)
    n, m = A.shape
    if n != m:
        raise NumericalError(f"Coefficient matrix must be square (got {n}x{m}).")
    if b.size != n:
        raise NumericalError(f"Right-hand side has {b.size} entries but matrix has {n} rows.")
    return A, b


def mat_mul(A, B) -> np.ndarray:
    A, B = _as_matrix(A), _as_matrix(B)
    if A.shape[1] != B.shape[0]:
        raise NumericalError(f"Cannot multiply {A.shape} by {B.shape}.")
    C = np.zeros((A.shape[0], B.shape[1]))
    for i in range(A.shape[0]):
        for j in range(B.shape[1]):
            C[i, j] = sum(A[i, k] * B[k, j] for k in range(A.shape[1]))
    return C


def transpose(A) -> np.ndarray:
    A = _as_matrix(A)
    return np.array([[A[i, j] for i in range(A.shape[0])] for j in range(A.shape[1])])


def gaussian_elimination(A, b, pivoting: bool = True) -> Solution:
    """Solve Ax=b by forward elimination (with partial pivoting) and back substitution."""
    A, b = _check_system(A, b)
    n = len(b)
    Ab = np.hstack([A, b.reshape(-1, 1)])
    steps, table = [f"Augmented matrix [A|b]:\n{np.array2string(Ab, precision=4)}"], []
    swaps = 0
    tiny = np.finfo(float).eps * max(1.0, float(np.max(np.abs(A)))) * n  # relative singularity threshold
    for k in range(n - 1):
        if pivoting:
            p = k + int(np.argmax(np.abs(Ab[k:, k])))
            if p != k:
                Ab[[k, p]] = Ab[[p, k]]
                swaps += 1
                steps.append(f"Pivot: swap R{k + 1} <-> R{p + 1}")
        if abs(Ab[k, k]) < tiny:
            raise NumericalError("Zero pivot encountered: matrix is singular (or needs pivoting).")
        for i in range(k + 1, n):
            m = Ab[i, k] / Ab[k, k]
            Ab[i, k:] -= m * Ab[k, k:]
            table.append({"step": len(table) + 1, "operation": f"R{i + 1} <- R{i + 1} - ({m:.4g}) R{k + 1}",
                          "multiplier": m})
        steps.append(f"After eliminating column {k + 1}:\n{np.array2string(Ab, precision=4)}")
    if abs(Ab[n - 1, n - 1]) < tiny:
        raise NumericalError("Matrix is singular: zero on the diagonal after elimination.")
    x = back_substitution(Ab[:, :n], Ab[:, n])
    for i in range(n):
        steps.append(f"x{i + 1} = {x[i]:.6g}")
    residual = float(np.max(np.abs(A @ x - b)))
    det = (-1) ** swaps * float(np.prod(np.diag(Ab[:, :n])))
    return Solution("Gaussian elimination" + (" (partial pivoting)" if pivoting else ""), x, table, steps,
                    error_estimate=residual, extra={"upper": Ab, "determinant": det,
                                                    "flops": round(2 * n ** 3 / 3)})


def back_substitution(U, c) -> np.ndarray:
    U, c = np.array(U, float), np.array(c, float)
    n = len(c)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (c[i] - sum(U[i, j] * x[j] for j in range(i + 1, n))) / U[i, i]
    return x


def forward_substitution(L, c) -> np.ndarray:
    L, c = np.array(L, float), np.array(c, float)
    n = len(c)
    y = np.zeros(n)
    for i in range(n):
        y[i] = (c[i] - sum(L[i, j] * y[j] for j in range(i))) / L[i, i]
    return y


def lu_decomposition(A):
    """Doolittle LU with partial pivoting: PA = LU. Returns (P, L, U)."""
    A = _as_matrix(A)
    n = A.shape[0]
    if A.shape[1] != n:
        raise NumericalError("LU needs a square matrix.")
    U, L, P = A.copy(), np.eye(n), np.eye(n)
    for k in range(n - 1):
        p = k + int(np.argmax(np.abs(U[k:, k])))
        if p != k:
            U[[k, p]] = U[[p, k]]
            P[[k, p]] = P[[p, k]]
            L[[k, p], :k] = L[[p, k], :k]
        if abs(U[k, k]) < 1e-14:
            raise NumericalError("Singular matrix in LU decomposition.")
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]
            U[i, k:] -= L[i, k] * U[k, k:]
    return P, L, U


def lu_solve(A, b) -> Solution:
    A, b = _check_system(A, b)
    P, L, U = lu_decomposition(A)
    y = forward_substitution(L, P @ b)
    x = back_substitution(U, y)
    steps = [f"P =\n{P}", f"L =\n{np.array2string(L, precision=4)}", f"U =\n{np.array2string(U, precision=4)}",
             f"Forward: Ly = Pb -> y = {np.round(y, 6)}", f"Backward: Ux = y -> x = {np.round(x, 6)}"]
    return Solution("LU decomposition", x, steps=steps, error_estimate=float(np.max(np.abs(A @ x - b))),
                    extra={"P": P, "L": L, "U": U})


def determinant(A) -> float:
    P, L, U = lu_decomposition(A)
    perm = [int(np.argmax(row)) for row in P]
    # parity of the permutation by counting cycle lengths
    seen, sign = set(), 1
    for i in range(len(perm)):
        if i in seen:
            continue
        j, length = i, 0
        while j not in seen:
            seen.add(j)
            j = perm[j]
            length += 1
        if length % 2 == 0:
            sign = -sign
    return float(sign * np.prod(np.diag(U)))


def inverse(A) -> np.ndarray:
    A = _as_matrix(A)
    n = A.shape[0]
    P, L, U = lu_decomposition(A)
    cols = [back_substitution(U, forward_substitution(L, P @ e)) for e in np.eye(n)]
    return np.array(cols).T


def is_diagonally_dominant(A) -> bool:
    A = _as_matrix(A)
    return all(abs(A[i, i]) >= sum(abs(A[i, j]) for j in range(A.shape[1]) if j != i) for i in range(A.shape[0]))


def _iterative(A, b, x0, tol, max_iter, gauss_seidel: bool) -> Solution:
    A, b = _check_system(A, b)
    n = len(b)
    if any(A[i, i] == 0 for i in range(n)):
        raise NumericalError("Zero on the diagonal: reorder equations before iterating.")
    name = "Gauss-Seidel" if gauss_seidel else "Jacobi"
    warnings = [] if is_diagonally_dominant(A) else [
        "Matrix is not diagonally dominant; convergence is not guaranteed."]
    x = np.zeros(n) if x0 is None else np.array(x0, float)
    table = []
    for k in range(1, max_iter + 1):
        x_new = x.copy()
        for i in range(n):
            src = x_new if gauss_seidel else x
            s = sum(A[i, j] * src[j] for j in range(n) if j != i)
            x_new[i] = (b[i] - s) / A[i, i]
        err = float(np.max(np.abs(x_new - x)))
        row = {"k": k, **{f"x{i + 1}": x_new[i] for i in range(n)}, "max|dx|": err}
        table.append(row)
        x = x_new
        if err < tol:
            return Solution(name, x, table, error_estimate=err, warnings=warnings)
        if not np.all(np.isfinite(x)):
            break
    return Solution(name, x, table, converged=False, warnings=warnings + ["Did not converge."])


def jacobi(A, b, x0=None, tol: float = 1e-8, max_iter: int = 500) -> Solution:
    return _iterative(A, b, x0, tol, max_iter, gauss_seidel=False)


def gauss_seidel(A, b, x0=None, tol: float = 1e-8, max_iter: int = 500) -> Solution:
    return _iterative(A, b, x0, tol, max_iter, gauss_seidel=True)


def condition_number(A) -> float:
    """Infinity-norm condition number ||A|| * ||A^-1||."""
    A = _as_matrix(A)
    norm = lambda M: max(sum(abs(v) for v in row) for row in M)  # noqa: E731
    return norm(A) * norm(inverse(A))
