import numpy as np
from scipy.linalg import solve

def apply_BC(K, F, bcs):
    ndof = K.shape[0]
    prescribed = np.zeros(ndof, dtype=bool)
    u0 = np.zeros(ndof)

    for bc in bcs:
        node, dofIdx, val = bc
        gdof = 2 * node if dofIdx == 1 else 2 * node + 1
        prescribed[gdof] = True
        u0[gdof] = val

    freeDOF = np.where(~prescribed)[0]
    fixedDOF = np.where(prescribed)[0]

    Fmod = F - K @ u0
    Kred = K[np.ix_(freeDOF, freeDOF)]
    Fred = Fmod[freeDOF]

    return Kred, Fred, freeDOF, u0

def solveSystem(Kred, Fred, freeDOF, u0):
    u = np.zeros(Kred.shape[0] + len(u0) - len(freeDOF))
    u[freeDOF] = solve(Kred, Fred)
    u += u0
    return u
