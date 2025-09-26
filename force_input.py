import numpy as np
from input import loads_input,L_total,numElem 

def qfunc(x):
    q = 0.0
    for load in loads_input:
        if load[0] == 'point':
            pos, magnitude = load[1], load[2]
            if abs(x - pos) < 0.5*L_total/numElem:  
                q -= magnitude

        elif load[0] == 'udl':
            start, end, intensity = load[1], load[2], load[3]
            if start <= x <= end:
                q += -intensity  

        elif load[0] == 'non_udl':
            start, end, func = load[1], load[2], load[3]
            if start <= x <= end:
                q += -func(x)
    return q