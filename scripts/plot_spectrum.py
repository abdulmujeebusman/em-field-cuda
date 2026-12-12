"""Verify CPU DFT output against numpy.fft.rfft and plot the spectrum.

Usage:
    python scripts/plot_spectrum.py [bins_file] [--out out/spectrum.png] [--N 1000] [--f1 50.0]
"""

import argparse
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("bins", nargs="?", default="out/dft_cpu_1000.txt")
    parser.add_argument("--out", default="out/spectrum.png")
    parser.add_argument("--N", type=int, default=1000)
    parser.add_argument("--f1", type=float, default=50.0)
    parser.add_argument("--f2", type=float, default=120.0)
    args = parser.parse_args()

    N = args.N
    t = np.arange(N) / N
    x = np.sin(2.0 * np.pi * args.f1 * t) + 0.5 * np.sin(2.0 * np.pi * args.f2 * t)
    ref = 2.0 * np.abs(np.fft.rfft(x))[: N // 2] / N

    cpu = np.loadtxt(args.bins)
    if len(cpu) != len(ref):
        raise ValueError(f"Expected {len(ref)} bins, got {len(cpu)} in {args.bins}")

    max_diff = float(np.max(np.abs(cpu - ref)))
    print(f"N={N}, f1={args.f1} Hz, f2={args.f2} Hz")
    print(f"max |dft_cpu - numpy.fft| = {max_diff:.2e}")

    try:
        import matplotlib.pyplot as plt

        freqs = np.arange(N // 2)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(freqs, cpu, lw=1.2, label="CPU DFT (f64)")
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Amplitude")
        ax.set_title(f"Spectrum (N={N}, f1={args.f1} Hz, f2={args.f2} Hz)")
        ax.set_xlim(0, min(200, N // 2))
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.out, dpi=150)
        print(f"Wrote {args.out}")
    except ImportError:
        print("matplotlib not installed; skipped plot.")


if __name__ == "__main__":
    main()
