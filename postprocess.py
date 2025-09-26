import numpy as np
import matplotlib.pyplot as plt
from gauss import shapeHermite


def postprocess(x_nodes, elem, u, E, I):
    plt.figure(figsize=(10,8))
    scale = 200
    xplot, wplot = [], []

    # Displacement plotting as before
    for e in range(elem.shape[0]):
        n1, n2 = elem[e]
        x1, x2 = x_nodes[n1], x_nodes[n2]
        Le = x2 - x1
        gd = [2*n1, 2*n1+1, 2*n2, 2*n2+1]
        ue = u[gd]
        xi_s = np.linspace(-1, 1, 21)

        for xi in xi_s:
            N, _ = shapeHermite(Le, xi)
            s = (xi + 1) / 2
            x_local = x1 + s * Le
            w_at = N @ ue
            xplot.append(x_local)
            wplot.append(w_at)

    plt.subplot(3,1,1)
    plt.plot(x_nodes, np.zeros_like(x_nodes), 'k--', linewidth=1, label='undeformed')
    plt.plot(xplot, scale*np.array(wplot), 'b-', linewidth=2, label='deformed')
    plt.xlabel('x (m)')
    plt.ylabel(f'w (scaled by {scale})')
    plt.title('Deformed shape (scaled)')
    plt.legend()

    # Moment calculation
    xM, M = [], []
    for e in range(elem.shape[0]):
        n1, n2 = elem[e]
        x1, x2 = x_nodes[n1], x_nodes[n2]
        Le = x2 - x1
        gd = [2*n1, 2*n1+1, 2*n2, 2*n2+1]
        ue = u[gd]
        xi_s = np.linspace(-1, 1, 21)
        for xi in xi_s:
            _, d2Ndx2 = shapeHermite(Le, xi)
            s = (xi + 1) / 2
            x_local = x1 + s * Le
            wpp = d2Ndx2 @ ue
            xM.append(x_local)
            M.append(E * I * wpp)

    plt.subplot(3,1,2)
    plt.plot(xM, M, 'r-', linewidth=2)
    plt.xlabel('x (m)')
    plt.ylabel('M (N-m)')
    plt.title('Bending moment')
    plt.grid(True)

    # Shear force by numerical differentiation of moment
    xM_arr = np.array(xM)
    M_arr = np.array(M)
    dM_dx = np.gradient(M_arr, xM_arr)
    
    plt.subplot(3,1,3)
    plt.plot(xM_arr, dM_dx, 'g-', linewidth=2)
    plt.xlabel('x (m)')
    plt.ylabel('V (N)')
    plt.title('Shear force')
    plt.grid(True)

    plt.tight_layout()
    plt.show()
