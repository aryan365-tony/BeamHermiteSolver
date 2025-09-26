import numpy as np
from stiffness import elemStiffConsistent
from force_input import qfunc

def assemble_global(x_nodes, elem, E, I):
    ndof = 2 * len(x_nodes)
    K = np.zeros((ndof, ndof))
    F = np.zeros(ndof)

    for e in range(elem.shape[0]):
        n1, n2 = elem[e]
        xe1, xe2 = x_nodes[n1], x_nodes[n2]
        Le = xe2 - xe1

        # Element stiffness and equivalent nodal forces
        Ke, fe = elemStiffConsistent(E, I, Le, lambda x: qfunc(x + xe1))

        # Global DOF mapping
        gDofs = [2*n1, 2*n1+1, 2*n2, 2*n2+1]

        # Assemble into global system
        for i_local, i_global in enumerate(gDofs):
            for j_local, j_global in enumerate(gDofs):
                K[i_global, j_global] += Ke[i_local, j_local]
        for i_local, i_global in enumerate(gDofs):
            F[i_global] += fe[i_local]

    return K, F
