import numpy as np
from bcapply import build_bcs

# Beam geometry
L_total = 15.0  # beam length
numElem = 60    # number of elements

numNodes = numElem + 1
x_nodes = np.linspace(0, L_total, numNodes)
ndof = 2 * len(x_nodes)
elem = np.array([[i, i+1] for i in range(numElem)])

# Material properties
E = 210e9  # Pa ,  Young's modulus
I = 700e-6 # m^4 , Moment of Inertia


# Input boundary conditions: (type, position)
# Type: fixed (no disp, no rot), roller (no vertical disp), pinned (no disp)
bcs_input = [
    ('fixed', 0.0),    # fixed support at x=0m
    ('roller', 10.0)   # roller at x=10m
]

bcs = build_bcs(bcs_input, x_nodes)

print("Boundary conditions (node, dofIdx, value):")
for bc in bcs:
    print(bc)

# Define loads input: (type, start_x, [end_x], magnitude)
# For point: ('point', x_pos, value)
# For udl:   ('udl', start_x, end_x, intensity)
# For non udl: ('non_udl', start_x, end_x, lambda x: function)
loads_input = [
    #('point', 7.5, -5000),             
    #('udl', 10.0, 15.0, 10000),        # Uniform distributed load from 10 to 15 m, 10kN/m
    ('non_udl',10.0, 15.0, lambda x: 10000)
]



