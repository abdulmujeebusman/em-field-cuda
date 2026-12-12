"""Plot the output of field.exe: field lines, |E| heat map and equipotentials.

Usage:  python scripts/plot_field.py [out/field.bin] [out/field.png]
Needs:  pip install numpy matplotlib
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm


def load(path):
    with open(path, "rb") as f:
        n = int(np.fromfile(f, np.int32, 1)[0])
        L = float(np.fromfile(f, np.float32, 1)[0])
        nc = int(np.fromfile(f, np.int32, 1)[0])
        charges = np.fromfile(f, np.float32, nc * 3).reshape(nc, 3)
        data = np.fromfile(f, np.float32, 3 * n * n).reshape(3, n, n)
    ex, ey, v = data  # each (N, N), row = y index, col = x index
    return n, L, charges, ex, ey, v


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "out/field.bin"
    dst = sys.argv[2] if len(sys.argv) > 2 else src.replace(".bin", ".png")
    n, L, charges, ex, ey, v = load(src)

    axis = np.linspace(-L, L, n)
    X, Y = np.meshgrid(axis, axis)
    mag = np.hypot(ex, ey)

    # streamplot is slow on huge grids; downsample to <= 256 points per side
    s = max(1, n // 256)

    fig, ax = plt.subplots(figsize=(8, 8), dpi=150)
    ax.set_facecolor("black")
    ax.pcolormesh(X[::s, ::s], Y[::s, ::s], mag[::s, ::s],
                  norm=LogNorm(vmin=max(mag.min(), 1e-3), vmax=mag.max()),
                  cmap="inferno", shading="auto")
    ax.streamplot(X[::s, ::s], Y[::s, ::s], ex[::s, ::s], ey[::s, ::s],
                  color="white", linewidth=0.6, density=1.6, arrowsize=0.7)

    # Equipotentials: clip V, since it diverges at the charges
    vlim = np.percentile(np.abs(v), 95)
    ax.contour(X[::s, ::s], Y[::s, ::s], np.clip(v, -vlim, vlim)[::s, ::s],
               levels=21, colors="cyan", linewidths=0.4, alpha=0.6)

    for x, y, q in charges:
        ax.plot(x, y, "o", ms=11, mec="white",
                color="#e74c3c" if q > 0 else "#3498db")
        ax.annotate("+" if q > 0 else "−", (x, y), color="white",
                    ha="center", va="center", fontsize=11, weight="bold")

    ax.set_xlim(-L, L)
    ax.set_ylim(-L, L)
    ax.set_aspect("equal")
    ax.set_title(f"Electric field, {len(charges)} charges, {n}x{n} grid "
                 f"(computed on GPU)\nwhite: field lines, colour: |E| (log), "
                 f"cyan: equipotentials", fontsize=10)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.tight_layout()
    fig.savefig(dst)
    print(f"Saved {dst}")


if __name__ == "__main__":
    main()
