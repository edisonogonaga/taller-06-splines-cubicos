
#Taller 06: Splines cúbicos  Edison Ogonaga

import numpy as np
import matplotlib.pyplot as plt


def evaluar_spline(xs, a, b, c, d, x):
    """Evalúa en x el spline con nodos xs y coeficientes a, b, c, d (arreglos)."""
    xs = np.array(xs)
    j = np.clip(np.searchsorted(xs, x) - 1, 0, len(a) - 1)  # tramo de cada x
    dx = x - xs[j]
    return a[j] + b[j]*dx + c[j]*dx**2 + d[j]*dx**3


def derivada1_tramo(j, x, xs, b, c, d):
    """Primera derivada S_j'(x) del tramo j."""
    dx = x - xs[j]
    return b[j] + 2*c[j]*dx + 3*d[j]*dx**2


def derivada2_tramo(j, x, xs, c, d):
    """Segunda derivada S_j''(x) del tramo j."""
    dx = x - xs[j]
    return 2*c[j] + 6*d[j]*dx


def lagrange(xs, ys, x):
    """Evaluacion de el polinomio interpolante de Lagrange en x"""
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    x_arr = np.asarray(x, dtype=float)
    resultado = np.zeros_like(x_arr, dtype=float)
    n = len(xs)
    for i in range(n):
        L_i = np.ones_like(x_arr, dtype=float)
        for j in range(n):
            if j != i:
                L_i *= (x_arr - xs[j]) / (xs[i] - xs[j])
        resultado += ys[i] * L_i
    return float(resultado) if np.ndim(x) == 0 else resultado


def f(x):
    return np.asarray(x, dtype=float)**3 - 5


if __name__ == "__main__":
    # Datos del ejercicio que hicimos en clase 
    xs = [0, 1, 2]
    ys = [-5, -4, 3]
    a = np.array([-5, -4])
    b = np.array([-0.5, 4])
    c = np.array([0, 4.5])
    d = np.array([1.5, -1.5])

    val_1_5 = evaluar_spline(xs, a, b, c, d, 1.5)
    print(f"S(1.5) = {val_1_5}")  

 
    s0_p1 = derivada1_tramo(0, 1, xs, b, c, d)
    s1_p1 = derivada1_tramo(1, 1, xs, b, c, d)
    s0_pp1 = derivada2_tramo(0, 1, xs, c, d)
    s1_pp1 = derivada2_tramo(1, 1, xs, c, d)

    print(f"S_0'(1)  = {s0_p1}")
    print(f"S_1'(1)  = {s1_p1}")
    print(f"S_0''(1) = {s0_pp1}")
    print(f"S_1''(1) = {s1_pp1}")

  
    d_err = np.array([1.5, 1.5])
    print("\nCon d1 = 1.5:")
    print(f"A) S_0'(1) == S_1'(1): {derivada1_tramo(0, 1, xs, b, c, d_err)} == {derivada1_tramo(1, 1, xs, b, c, d_err)}")
    print(f"B) S_1''(2) == 0:      {derivada2_tramo(1, 2, xs, c, d_err)} == 0")
    print(f"C) S_1(1) == -4:       {evaluar_spline(xs, a, b, c, d_err, 1)} == -4")
    print(f"D) S_1(2) == 3:        {evaluar_spline(xs, a, b, c, d_err, 2)} == 3")
    print(f"   S_0''(1) == S_1''(1): {derivada2_tramo(0, 1, xs, c, d_err)} == {derivada2_tramo(1, 1, xs, c, d_err)}")

    # =========================================================================
    # Comparación con el polinomio de Lagrange
    # =========================================================================
    x_grid = np.linspace(0, 2, 1001)
    f_vals = f(x_grid)
    S_vals = evaluar_spline(xs, a, b, c, d, x_grid)
    P_vals = lagrange(xs, ys, x_grid)

    P_05 = lagrange(xs, ys, 0.5)
    S_05 = evaluar_spline(xs, a, b, c, d, 0.5)
    print("\n--- Comparación con el polinomio de Lagrange ---")
    print(f"f(0.5) = {f(0.5):.4f}")
    print(f"P(0.5) = {P_05:.4f}")
    print(f"S(0.5) = {S_05:.4f}")

    
    err_P = np.abs(f_vals - P_vals)
    err_S = np.abs(f_vals - S_vals)
    max_err_P = np.max(err_P)
    max_err_S = np.max(err_S)

    print(f"Error máximo Lagrange:       {max_err_P:.4f}")
    print(f"Error máximo Spline natural: {max_err_S:.4f}")

    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    
    axes[0].plot(x_grid, f_vals, "k-", linewidth=2, label=r"$f(x) = x^3 - 5$")
    axes[0].plot(x_grid, P_vals, "--", linewidth=1.8, label="Lagrange $P(x)$")
    axes[0].plot(x_grid, S_vals, "-.", linewidth=1.8, label="Spline natural $S(x)$")
    axes[0].scatter(xs, ys, color="red", zorder=5, label="Datos")
    axes[0].set_title("(a) Función exacta e interpolantes")
    axes[0].set_xlabel("$x$")
    axes[0].set_ylabel("$y$")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(x_grid, err_P, "--", linewidth=1.8, label=r"$|f(x) - P(x)|$")
    axes[1].plot(x_grid, err_S, "-.", linewidth=1.8, label=r"$|f(x) - S(x)|$")
    axes[1].set_title("(b) Errores absolutos")
    axes[1].set_xlabel("$x$")
    axes[1].set_ylabel("Error absoluto")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.suptitle("Gráfica 1: Comparación de interpolantes en [0, 2]")
    plt.tight_layout()
    plt.show()
