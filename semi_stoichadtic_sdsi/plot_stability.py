"""Generate exact SDSI absolute stability region plots (Theorem 4).

Theorem 4 (Closed-Form SDSI Linear Stability Function):
    G(z_A, z_L) = (1 + z_A) * (1 + z_L / (1 + alpha * |z_L|))
for z_A = dt * lambda_A in C, z_L = dt * lambda_L in C, alpha >= 0.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def sdsi_amplification(z_A: complex, z_L: np.ndarray, alpha: float) -> np.ndarray:
    return (1.0 + z_A) * (1.0 + z_L / (1.0 + alpha * np.abs(z_L)))


def main():
    x = np.linspace(-8.0, 2.0, 600)
    y = np.linspace(-5.0, 5.0, 600)
    X, Y = np.meshgrid(x, y)
    Z_L = X + 1j * Y

    # Reference Forward Euler circle |1 + z_L| = 1
    theta = np.linspace(0, 2 * np.pi, 400)
    euler_x = -1.0 + np.cos(theta)
    euler_y = np.sin(theta)

    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.2), constrained_layout=True)

    # Row 1: Pure dissipative stability (z_A = 0) across alpha
    row1_specs = [
        (0.0, 0.0, r"$\alpha = 0$ (Forward Euler, $z_A = 0$)"),
        (0.0, 0.25, r"$\alpha = 0.25$ ($r_{\max} = 4$, $z_A = 0$)"),
        (0.0, 0.50, r"$\alpha = 0.50$ (Uncond. Real Stable, $z_A = 0$)"),
    ]
    # Row 2: Optimal L-stable damping (alpha = 1.0) across activation levels z_A
    row2_specs = [
        (0.0, 1.0, r"$\alpha = 1.0$, $z_A = 0$ (L-Stable)"),
        (0.5, 1.0, r"$\alpha = 1.0$, $z_A = 0.5$"),
        (1.0, 1.0, r"$\alpha = 1.0$, $z_A = 1.0$"),
    ]

    for row_idx, specs in enumerate([row1_specs, row2_specs]):
        for col_idx, (z_A, alpha, title) in enumerate(specs):
            ax = axes[row_idx, col_idx]
            G_abs = np.abs(sdsi_amplification(z_A, Z_L, alpha))
            stable = (G_abs <= 1.0).astype(float)

            ax.contourf(X, Y, stable, levels=[0.5, 1.5], colors=["#00b4c6"], alpha=0.85)
            ax.contour(X, Y, G_abs, levels=[1.0], colors=["#d62728"], linewidths=1.8)
            ax.plot(euler_x, euler_y, "r--", linewidth=1.1, label="Fwd. Euler ($|1+z_L|\\leq 1$)")

            ax.axhline(0, color="gray", linewidth=0.6, alpha=0.6)
            ax.axvline(0, color="gray", linewidth=0.6, alpha=0.6)
            ax.set_xlim(-8, 2)
            ax.set_ylim(-5, 5)
            ax.set_aspect("equal", "box")
            ax.grid(True, linestyle=":", alpha=0.45)
            ax.set_title(title, fontsize=9.5, fontweight="bold")
            if row_idx == 1:
                ax.set_xlabel(r"$\mathrm{Re}(z_L)$", fontsize=9)
            if col_idx == 0:
                ax.set_ylabel(r"$\mathrm{Im}(z_L)$", fontsize=9)

    fig.suptitle(
        r"SDSI Absolute Stability Regions $\mathcal{S}_\alpha(z_A) = \{z_L \in \mathbb{C} : |G(z_A, z_L)| \leq 1\}$",
        fontsize=11.5,
        fontweight="bold",
    )

    out_path = Path(__file__).parent / "stability.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
