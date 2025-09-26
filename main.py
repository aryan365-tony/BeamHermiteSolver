import numpy as np
from input import x_nodes, ndof, elem, E, I, bcs
from global_system import assemble_global
from solver import apply_BC
from scipy.linalg import solve
from postprocess import postprocess

def main():
    # Assemble global system
    K, F = assemble_global(x_nodes, elem, E, I)
    np.set_printoptions(precision=2, suppress=True)
    print("Global stiffness matrix K:")
    print(K)

    # Apply BCs and solve
    Kred, Fred, freeDOF, u0 = apply_BC(K, F, bcs)
    u = np.zeros(ndof)
    u[freeDOF] = solve(Kred, Fred)
    u += u0

    # Extract displacements/rotations
    w = u[0::2]
    theta = u[1::2]

    print("\nNodal deflections w (m):")
    for i, defl in enumerate(w):
        print(f"Node {i}: {defl:.6e}")

    print("\nNodal rotations theta (rad):")
    for i, rot in enumerate(theta):
        print(f"Node {i}: {rot:.6e}")

    print(f"Max deflection (abs): {np.max(np.abs(w)):.6e} m at node {np.argmax(np.abs(w)) + 1}")

    # Postprocess (plots)
    postprocess(x_nodes, elem, u, E, I)

if __name__ == "__main__":
    main()
