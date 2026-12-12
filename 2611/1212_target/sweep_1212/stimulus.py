"""AP visual stimulus, 2026-12-12. Seconds, metres, radians. Python 3."""
from math import pi, sin, cos, ceil
import csv

T = 721/6
# frequency Hz, phase origin s, end s
BLOCKS = [(0.1,3,53), (0.2,53,78), (0.3,78,284/3),
          (0.4,284/3,643/6), (0.5,643/6,703/6)]

def stimulus(t):
    """Return displacement, velocity, acceleration. Quest world Z = base Z - displacement."""
    if t <= 0 or t >= T:
        return 0., 0., 0.
    f, start, end = next((b for b in BLOCKS if t < b[2]), BLOCKS[-1])
    w = 2*pi*f
    A = 0.05/w
    phase = w*(t-start)
    u = min(t/3, 1., (T-t)/3)
    E = u**3*(10-15*u+6*u*u)
    Et = 30*u*u*(1-u)**2*(1 if t < 3 else -1)/3
    Ett = 60*u*(1-u)*(1-2*u)/9
    s, c = sin(phase), cos(phase)
    return (A*E*s, A*(Et*s+E*w*c), A*((Ett-E*w*w)*s+2*Et*w*c))

def export(rate=100):
    with open(f'ap_{rate}Hz.csv','w',newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['time_s','x_m','v_m_s','a_m_s2'])
        for i in range(ceil(T*rate)+1):
            t = i/rate
            writer.writerow([t,*stimulus(t)])

if __name__ == '__main__':
    export()
