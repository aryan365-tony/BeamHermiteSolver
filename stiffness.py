import numpy as np
from gauss import gaussPoints, shapeHermite

def elemStiffConsistent(E, I, L, q_on_local):
    xiGP, wGP = gaussPoints(3)
    Ke = np.zeros((4,4))
    fe = np.zeros(4)
    J = L / 2

    for k in range(len(xiGP)):
        xi = xiGP[k]
        w = wGP[k]
        N, d2Ndx2 = shapeHermite(L, xi)
        s = (xi + 1) / 2
        x_local = s * L
        qx = q_on_local(x_local)
        B = d2Ndx2.reshape(1,4)
        Ke += (E * I) * (B.T @ B) * J * w
        fe += N * qx * J * w

    return Ke, fe
