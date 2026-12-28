

#Taller 06: Splines cúbicos  Edison Ogonaga

import os
import numpy as np
import matplotlib.pyplot as plt

from taller_06_splines_cubicos import evaluar_spline, lagrange


def spline_natural(xs, ys):
    """Coeficientes a, b, c, d del spline cúbico natural (algoritmo 3.4)."""
    n = len(xs) - 1              
    a = np.array(ys, dtype=float)

    # Paso 1
    h = np.zeros(n)
    for i in range(n):
        h[i] = xs[i + 1] - xs[i]

    # Paso 2
    alpha = np.zeros(n)
    for i in range(1, n):
        alpha[i] = (3 / h[i]) * (a[i + 1] - a[i]) - (3 / h[i - 1]) * (a[i] - a[i - 1])

    # Paso 3
    l = np.ones(n)
    mu = np.zeros(n)
    z = np.zeros(n)
    for i in range(1, n):
        l[i] = 2*(xs[i + 1] - xs[i - 1]) - h[i - 1]*mu[i - 1]
        mu[i] = h[i] / l[i]
        z[i] = (alpha[i] - h[i - 1]*z[i - 1]) / l[i]

    # Paso 4
    b = np.zeros(n)
    c = np.zeros(n + 1)          
    d = np.zeros(n)
    for j in range(n - 1, -1, -1):
        c[j] = z[j] - mu[j]*c[j + 1]
        b[j] = (a[j + 1] - a[j])/h[j] - h[j]*(c[j + 1] + 2*c[j])/3
        d[j] = (c[j + 1] - c[j])/(3*h[j])

    return a[:n], b, c[:n], d


def runge(x):
    return 1.0 / (1.0 + np.asarray(x, dtype=float)**2)


def marea(t):
    return np.cos(2*np.pi*t/12.42) + 0.3*np.cos(2*np.pi*t/12)


if __name__ == "__main__":
    # =========================================================================
    # 1. Verificación con los tres puntos de la parte B
    # =========================================================================
    a3, b3, c3, d3 = spline_natural([0, 1, 2], [-5, -4, 3])
    print("=== Verificación (3 puntos de la parte B) ===")
    print("a =", a3)
    print("b =", b3)
    print("c =", c3)
    print("d =", d3)

    # =========================================================================
    # 2. Cinco puntos de la clase
    # =========================================================================
    xs5 = [-30, -16, -7, 6, 20]
    ys5 = [17, 15, 10, 7, 12]
    a5, b5, c5, d5 = spline_natural(xs5, ys5)
    s5_en_0 = evaluar_spline(xs5, a5, b5, c5, d5, 0)

    print("\n=== Cinco puntos de la clase ===")
    print(f"c1 = {c5[1]:.6f}")
    print(f"c2 = {c5[2]:.6f}")
    print(f"c3 = {c5[3]:.6f}")
    print(f"S(0) = {s5_en_0:.4f}")

    # =========================================================================
    # 3. Más nodos: f(x) = 1 / (1 + x^2) en [-5, 5]
    # =========================================================================
    x_eval = np.linspace(-5, 5, 1001)
    f_eval = runge(x_eval)

    print("\n=== Más nodos: 1 / (1 + x^2) en [-5, 5] ===")
    for n in [12, 24]:
        xn = np.linspace(-5, 5, n + 1)
        yn = runge(xn)

        an, bn, cn, dn = spline_natural(xn, yn)
        S_eval = evaluar_spline(xn, an, bn, cn, dn, x_eval)
        P_eval = lagrange(xn, yn, x_eval)

        err_S = np.max(np.abs(f_eval - S_eval))
        err_P = np.max(np.abs(f_eval - P_eval))
        print(f"n = {n:2d} -> Error máx Spline (3 sig): {err_S:.3g} ({err_S:.6f}) | "
              f"Error máx Lagrange (4 sig): {err_P:.4g} ({err_P:.6f})")

    # =========================================================================
    # 4. Un conjunto de 721 datos (marea durante 30 días)
    # =========================================================================
    ts = np.arange(0, 721)         
    ys_marea = marea(ts)
    t = np.linspace(0, 720, 43201)    

    am, bm, cm, dm = spline_natural(ts, ys_marea)
    S_marea = evaluar_spline(ts, am, bm, cm, dm, t)
    error_marea = np.abs(marea(t) - S_marea)

    m = (t >= 24) & (t <= 696)
    err_total = np.max(error_marea)
    err_interior = np.max(error_marea[m])

    print("\n=== Nivel del mar (721 datos, 30 días) ===")
    print(f"Error máximo en [0, 720]:   {err_total:.3g} m ({err_total:.6f})")
    print(f"Error máximo en [24, 696]:  {err_interior:.3g} m ({err_interior:.6f})")

    # Gráfica 2: Error absoluto en los 30 días
    dias = t / 24.0
    plt.figure(figsize=(10, 4.8))
    plt.semilogy(dias, error_marea, linewidth=0.9, label=r"$|h(t) - S(t)|$")
    plt.axvline(1, color="red", linestyle="--", alpha=0.7, label="Día 1 y Día 29 (límites del interior)")
    plt.axvline(29, color="red", linestyle="--", alpha=0.7)
    plt.xlim(0, 30)
    plt.ylim(1e-6, 5e-2)
    plt.title("Gráfica 2: Error absoluto del spline natural en los 30 días")
    plt.xlabel("Tiempo (días)")
    plt.ylabel("Error absoluto $|h(t) - S(t)|$ (m)")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend(loc="upper center")
    plt.tight_layout()

    ruta_grafica = os.path.join(os.path.dirname(os.path.abspath(__file__)), "grafica_2.png")
    plt.savefig(ruta_grafica, dpi=150)
    print(f"\nGráfica 2 guardada en: {ruta_grafica}")
    plt.show()
