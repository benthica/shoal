import statistics
import subprocess
import sys
import time


def python_train_20_steps(lr: float = 0.25) -> tuple[float, float, float]:
    w, b = 0.0, 0.0
    for _ in range(20):
        e1 = (w * 0.0 + b) - 1.0
        e2 = (w * 1.0 + b) - 3.0
        dw = e1 * 0.0 + e2 * 1.0
        db = e1 + e2
        w -= lr * dw
        b -= lr * db
    loss = ((w * 0.0 + b) - 1.0) ** 2 + ((w * 1.0 + b) - 3.0) ** 2
    return w, b, loss


def bench_python(rounds: int = 18, inner: int = 1000) -> float:
    samples = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        for _ in range(inner):
            python_train_20_steps()
        dt_us = (time.perf_counter() - t0) * 1e6 / inner
        samples.append(dt_us)
    return statistics.median(samples)


def bench_shoal_bin(bin_path: str, rounds: int = 7) -> float:
    samples = []
    for _ in range(rounds):
        res = subprocess.run([bin_path], capture_output=True, text=True, check=True)
        for line in res.stdout.splitlines():
            if line.startswith("100k_x20_ms:"):
                ms = float(line.split(":", 1)[1].strip())
                # ms for 100,000 runs of 20 steps -> microseconds per 20-step run
                samples.append((ms * 1000.0) / 100000.0)
    return statistics.median(samples) if samples else 0.0


if __name__ == "__main__":
    py_us = bench_python()
    print(f"Pure Python (20 linear SGD steps): {py_us:.2f} us/run")
    if len(sys.argv) > 1:
        shoal_us = bench_shoal_bin(sys.argv[1])
        print(f"Shoal C99 -O3 (20 linear SGD steps, incl. process overhead): {shoal_us:.2f} us/run")
        if shoal_us > 0:
            print(f"Speedup vs Python: {py_us / shoal_us:.1f}x")
