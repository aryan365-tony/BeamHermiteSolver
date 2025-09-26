import numpy as np

def gaussPoints(n):
    if n == 1:
        return np.array([0]), np.array([2])
    elif n == 2:
        return np.array([-1/np.sqrt(3), 1/np.sqrt(3)]), np.array([1,1])
    elif n == 3:
        return np.array([-np.sqrt(3/5), 0, np.sqrt(3/5)]), np.array([5/9, 8/9, 5/9])
    else:
        raise NotImplementedError("Gauss points for n > 3 not implemented")

def shapeHermite(L, xi):
    s = (xi + 1) / 2
    phi1 = 1 - 3*s**2 + 2*s**3
    phi2 = s - 2*s**2 + s**3
    phi3 = 3*s**2 - 2*s**3
    phi4 = -s**2 + s**3

    N = np.array([phi1, L*phi2, phi3, L*phi4])

    d2phi1_ds2 = -6 + 12*s
    d2phi2_ds2 = -4 + 6*s
    d2phi3_ds2 = 6 - 12*s
    d2phi4_ds2 = -2 + 6*s

    d2Ndx2 = np.array([
        d2phi1_ds2 / L**2,
        (L * d2phi2_ds2) / L**2,
        d2phi3_ds2 / L**2,
        (L * d2phi4_ds2) / L**2
    ])

    return N, d2Ndx2
