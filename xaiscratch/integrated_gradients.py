import numpy as np


def integrated_gradients(grad_f, x, baseline=None, steps=64):
    """Integrated gradients (Sundararajan et al., 2017).

    attr_i = (x_i - x'_i) * integral_0^1 dF/dx_i(x' + a (x - x')) da,
    approximated with the trapezoidal rule. grad_f maps an (n, d) array
    to the (n, d) gradients of the scalar output.

    Completeness: sum(attr) ~= F(x) - F(baseline), improving with steps.
    """
    x = np.asarray(x, dtype=float)
    baseline = np.zeros_like(x) if baseline is None else np.asarray(baseline, dtype=float)
    alphas = np.linspace(0.0, 1.0, steps + 1)
    path = baseline + alphas[:, None] * (x - baseline)
    grads = np.asarray(grad_f(path), dtype=float)
    avg = (grads[:-1] + grads[1:]).sum(axis=0) / (2 * steps)
    return (x - baseline) * avg
