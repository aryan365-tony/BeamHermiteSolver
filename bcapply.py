import numpy as np

# DOF indices
DOF_W = 0     # vertical displacement
DOF_THETA = 1 # rotation

def build_bcs(bcs_input, x_nodes):
    bcs = []
    for bc_type, x_pos in bcs_input:
        # Find closest node index
        node = np.argmin(np.abs(x_nodes - x_pos))

        if bc_type == 'fixed':
            # fixed: w=0, theta=0
            bcs.append([node, DOF_W+1, 0])     # dofIdx 1 means w=0 (vertical displacement)
            bcs.append([node, DOF_THETA+1, 0]) # dofIdx 2 means theta=0 (rotation)
        elif bc_type == 'pinned':
            # pinned: w=0 only
            bcs.append([node, DOF_W+1, 0])
        elif bc_type == 'roller':
            # roller: w=0 only
            bcs.append([node, DOF_W+1, 0])
        else:
            raise ValueError(f"Unknown BC type '{bc_type}'. Use 'fixed', 'pinned', or 'roller'.")
    return bcs
