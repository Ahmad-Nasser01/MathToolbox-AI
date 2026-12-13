# Experiment results

## 1. Root finding (x^3 - x - 2, tol 1e-14)

| method         |   iterations |   root |   abs error |   observed order p |
|:---------------|-------------:|-------:|------------:|-------------------:|
| Bisection      |           47 |  1.521 |   5.995e-15 |             1      |
| False position |           27 |  1.521 |   1.998e-15 |             0.9997 |
| Secant         |            8 |  1.521 |   0         |             1.629  |
| Newton         |            7 |  1.521 |   0         |             2.001  |

![](roots_convergence.png)

## 2. Numerical integration of e^x on [0,1]

|   n |   Trapezoidal |   Midpoint |   Simpson 1/3 |   Simpson 3/8 |
|----:|--------------:|-----------:|--------------:|--------------:|
|   2 |     3.565e-02 |  1.777e-02 |     5.793e-04 |     1.646e-05 |
|   4 |     8.940e-03 |  4.467e-03 |     3.701e-05 |     1.034e-06 |
|   8 |     2.237e-03 |  1.118e-03 |     2.326e-06 |     6.471e-08 |
|  16 |     5.593e-04 |  2.796e-04 |     1.456e-07 |     4.046e-09 |
|  32 |     1.398e-04 |  6.992e-05 |     9.103e-09 |     2.529e-10 |
|  64 |     3.496e-05 |  1.748e-05 |     5.690e-10 |     1.581e-11 |
| 128 |     8.740e-06 |  4.370e-06 |     3.556e-11 |     9.890e-13 |
| 256 |     2.185e-06 |  1.092e-06 |     2.222e-12 |     6.262e-14 |

Observed orders: Trapezoidal: 2.00, Midpoint: 2.00, Simpson 1/3: 3.99, Simpson 3/8: 4.00

![](integration_error.png)

## 3. Finite differences

Best h: forward ≈ 1.0e-08 (theory √ε ≈ 1.5e-8), central ≈ 3.2e-06 (theory ε^(1/3) ≈ 6e-6). Below these, round-off dominates.

![](differentiation_error.png)

## 4. ODE solvers

|         h |     Euler |      Heun |       RK4 |
|----------:|----------:|----------:|----------:|
| 2.000e-01 | 4.599e-01 | 3.115e-02 | 6.138e-05 |
| 1.000e-01 | 2.491e-01 | 8.402e-03 | 4.169e-06 |
| 5.000e-02 | 1.300e-01 | 2.182e-03 | 2.716e-07 |
| 2.500e-02 | 6.644e-02 | 5.558e-04 | 1.733e-08 |
| 1.250e-02 | 3.359e-02 | 1.403e-04 | 1.095e-09 |
| 6.250e-03 | 1.689e-02 | 3.523e-05 | 6.877e-11 |

Observed orders: Euler: 0.96, Heun: 1.96, RK4: 3.96

![](ode_error.png)

## 5. Linear systems

|   n |   GE time [s] |   GS time [s] |   GS iters |   numpy time [s] |   GE max error |   GE flops 2n³/3 |
|----:|--------------:|--------------:|-----------:|-----------------:|---------------:|-----------------:|
|  10 |       0.00388 |      0.000696 |         13 |         5.5e-06  |       4.16e-17 |       667        |
|  20 |       0.033   |      0.00154  |         11 |         1.1e-05  |       2.08e-17 |         5.33e+03 |
|  40 |       0.0127  |      0.00452  |         10 |         1.35e-05 |       3.47e-17 |         4.27e+04 |
|  80 |       0.0255  |      0.0121   |          8 |         3.54e-05 |       3.12e-17 |         3.41e+05 |
| 120 |       0.036   |      0.0246   |          8 |         0.0171   |       2.08e-17 |         1.15e+06 |

![](linear_runtime.png)

Ill-conditioning (Hilbert matrix, x = ones):

|   n |   cond_inf(H) |   rel error |
|----:|--------------:|------------:|
|   2 |     2.700e+01 |   6.661e-16 |
|   4 |     2.837e+04 |   1.517e-13 |
|   6 |     2.907e+07 |   3.223e-10 |
|   8 |     3.387e+10 |   6.976e-08 |
|  10 |     3.535e+13 |   1.609e-04 |

## 6. Recognition quality

| channel                 | input                                                        | method      | method ok   | solved correctly   | recognised                                                                                  |   confidence |   latency [s] |
|:------------------------|:-------------------------------------------------------------|:------------|:------------|:-------------------|:--------------------------------------------------------------------------------------------|-------------:|--------------:|
| text                    | Use bisection for f(x) = x^3 - x - 2 on [1, 2] with toleranc | bisection   | True        | True               |                                                                                             |              |               |
| text                    | ∫₀² x² dx Simpson's 1/3, n = 4                               | simpson13   | True        | True               |                                                                                             |              |               |
| text                    | \int_{0}^{1} e^{x} dx, trapezoidal, n = 50                   | trapezoidal | True        | True               |                                                                                             |              |               |
| text                    | Newton-Raphson f(x) = cos(x) - x, x0 = 1                     | newton      | True        | True               |                                                                                             |              |               |
| text                    | secant for e^x - 3x, x0 = 0, x1 = 1                          | secant      | True        | True               |                                                                                             |              |               |
| text                    | Solve 2x + y - z = 8, -3x - y + 2z = -11, -2x + y + 2z = -3  | gauss       | True        | True               |                                                                                             |              |               |
| text                    | Lagrange x = [1, 2, 4], y = [1, 4, 16], estimate f(3)        | lagrange    | True        | True               |                                                                                             |              |               |
| text                    | RK4 y' = x + y, y(0) = 1, h = 0.1, find y(0.5)               | rk4         | True        | True               |                                                                                             |              |               |
| text                    | Find a root of x^2 - 2 between 1 and 2                       | bisection   | True        | True               |                                                                                             |              |               |
| text                    | Shopping list: milk, eggs                                    |             | True        | True               |                                                                                             |              |               |
| image (local OCR)       | integral_simpson.png                                         | simpson13   | True        | True               | S。x dx 2 / Integrate x^2 from 0 to 2 / using Simpson's 1/3 rule, n = 4                     |        0.921 |          3.66 |
| image (local OCR)       | bisection_printed.png                                        | bisection   | True        | True               | Use bisection to find the root of / f(x) = x^3 - x - 2 on [1, 2] / tolerance 0.001          |        0.933 |          2.13 |
| image (local OCR)       | gauss_system.png                                             | gauss       | True        | True               | Solve by Gaussian elimination: / 2x + y - z = 8 / -3x-y + 2z =-11 / -2x+ y+ 2z=-3           |        0.92  |          2.58 |
| image (local OCR)       | newton_handwritten.png                                       | newton      | True        | True               | Newtow-Raphsow / f(x) = cos(x) -x / x0 = 1, tol = 0.000001                                  |        0.934 |          1.88 |
| image (local OCR)       | not_math.png                                                 |             | True        | True               | Shopping list: milk, eggs, bread                                                            |        0.997 |          2.86 |
| voice (Whisper base.en) | voice_bisection.wav                                          | bisection   | True        | True               | Use bisection for x cubed minus x minus two, between one and two, tolerance 0.001.          |        0.962 |          2.43 |
| voice (Whisper base.en) | voice_simpson.wav                                            | simpson13   | True        | True               | Integrate x squared from zero to two using Simpson's one-third rule with n equals four.     |        0.939 |          0.87 |
| voice (Whisper base.en) | voice_newton.wav                                             | newton      | True        | True               | Use Newton's method for x squared minus two, starting at one.                               |        0.937 |          0.79 |
| voice (Whisper base.en) | voice_rk4.wav                                                | rk4         | True        | True               | Use Runge-Kutta for y prime equals x plus y, y of 0 equals 1, step size 0.1, find y of 0.5. |        0.94  |          1    |

Accuracy by channel:

| channel                 |   method ok |   solved correctly |
|:------------------------|------------:|-------------------:|
| image (local OCR)       |        100% |               100% |
| text                    |        100% |               100% |
| voice (Whisper base.en) |        100% |               100% |
