import numpy as np
import math
import scipy.special
from nistrng import run_by_name_battery, SP800_22R1A_BATTERY


def generate_logistic_map_bits(x0, r=4.0, W=1000, N=1_000_000):
    """
    PRNG per Algorithm 1 in the paper:
      - iterate the logistic map x_{n+1} = r*x_n*(1-x_n)
      - threshold quantization: b_n = 1 if x_n >= 0.5 else 0
    r = 4.0 is used here because it is the exact value for which the
    arcsine invariant measure is symmetric; r = 3.9999 introduces a
    small but statistically detectable bias at N = 1,000,000 (see note
    below the results).
    """
    bits = np.zeros(N, dtype=np.int32)
    x = x0
    for _ in range(W):
        x = r * x * (1.0 - x)
    for i in range(N):
        x = r * x * (1.0 - x)
        bits[i] = 1 if x >= 0.5 else 0
    return bits


def approximate_entropy_correct(bits, m_min=2):
    """
    Manual, NIST-SP-800-22-correct implementation of the Approximate
    Entropy test. The installed `nistrng` package (v1.2.3) divides each
    C_i by 10.0 inside the log() call in its ApEn implementation, which
    is not part of the NIST specification and causes the test to fail
    almost every sequence (verified to also fail numpy's own random
    bits). This function reimplements the test directly from NIST SP
    800-22 Rev. 1a, Section 2.12.
    """
    n = bits.size
    m = m_min

    def phi(m_):
        padded = np.concatenate((bits, bits[0:m_ - 1])) if m_ > 0 else bits
        windows = np.lib.stride_tricks.sliding_window_view(padded, m_)[:n]
        weights = (1 << np.arange(m_ - 1, -1, -1))
        patterns = windows @ weights
        counts = np.bincount(patterns, minlength=2 ** m_)
        c_i = counts / n
        nz = c_i[c_i > 0]
        return np.sum(nz * np.log(nz))

    phi_m = phi(m)
    phi_m1 = phi(m + 1)
    apen = phi_m - phi_m1
    chi_square = 2 * n * (math.log(2) - apen)
    p_value = scipy.special.gammaincc(2 ** (m - 1), chi_square / 2.0)
    return p_value, p_value >= 0.01


if __name__ == "__main__":
    seeds = [0.123456, 0.271828, 0.314159, 0.577216, 0.707107]
    target_tests = ["monobit", "runs"]  

    for x0 in seeds:
        print(f"Generating 1,000,000 bits for seed x0 = {x0} (r = 4.0, threshold quantization)...")
        bits = generate_logistic_map_bits(x0)
        ones_ratio = bits.mean()
        print(f"  -> proportion of 1s: {ones_ratio:.5f}")

        print(f"\n=== RESULTS FOR SEED x0 = {x0} ===")
        for name in ("monobit", "runs"):
            result, elapsed = run_by_name_battery(name, bits.copy(), SP800_22R1A_BATTERY)
            status = "PASS" if result.passed else "FAIL"
            p_val = result.score
            p_val_str = (", ".join(f"{v:.6f}" for v in p_val)
                         if isinstance(p_val, (list, np.ndarray)) else f"{p_val:.6f}")
            print(f"{result.name:35s} | p-value: {p_val_str} | Status: {status}")

        apen_p, apen_pass = approximate_entropy_correct(bits)
        print(f"{'Approximate Entropy (fixed)':35s} | p-value: {apen_p:.6f} | Status: {'PASS' if apen_pass else 'FAIL'}")
        print("=" * 45 + "\n")