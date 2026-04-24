from __future__ import annotations

import numpy as np


def default_corr_lags(n_steps: int) -> int:
    return max(1, min(24, n_steps - 1, n_steps // 4))


def acf(values: np.ndarray, nlags: int) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    if x.ndim != 1:
        raise ValueError("ACF expects a 1D array.")
    if x.size == 0:
        return np.zeros(1, dtype=float)

    x_centered = x - float(np.mean(x))
    denom = float(np.dot(x_centered, x_centered))
    if denom < 1e-12:
        out = np.zeros(nlags + 1, dtype=float)
        out[0] = 1.0
        return out

    nlags = int(max(0, min(nlags, x.size - 1)))
    out = np.empty(nlags + 1, dtype=float)
    out[0] = 1.0
    for lag in range(1, nlags + 1):
        out[lag] = float(np.dot(x_centered[:-lag], x_centered[lag:]) / denom)
    return out


def pacf_from_acf(acf_values: np.ndarray) -> np.ndarray:
    acf_values = np.asarray(acf_values, dtype=float)
    if acf_values.ndim != 1 or acf_values.size == 0:
        raise ValueError("PACF expects a non-empty 1D ACF array.")

    nlags = acf_values.size - 1
    pacf = np.zeros(nlags + 1, dtype=float)
    pacf[0] = 1.0
    if nlags == 0:
        return pacf

    phi = np.zeros((nlags + 1, nlags + 1), dtype=float)
    sigma = np.zeros(nlags + 1, dtype=float)
    phi[1, 1] = acf_values[1]
    pacf[1] = phi[1, 1]
    sigma[1] = max(1e-12, 1.0 - phi[1, 1] ** 2)

    for k in range(2, nlags + 1):
        numer = acf_values[k] - float(np.dot(phi[k - 1, 1:k], acf_values[1:k][::-1]))
        denom = sigma[k - 1] if sigma[k - 1] > 1e-12 else 1e-12
        phi[k, k] = numer / denom
        for j in range(1, k):
            phi[k, j] = phi[k - 1, j] - phi[k, k] * phi[k - 1, k - j]
        sigma[k] = max(1e-12, sigma[k - 1] * (1.0 - phi[k, k] ** 2))
        pacf[k] = phi[k, k]

    return pacf
