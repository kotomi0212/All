from pathlib import Path
from sweep_1212.stimulus import *
import json, pandas as pd, numpy as np
folders=sorted(Path('../../research_sync/recordings/saved').glob('20261212_seguchi_ap_stepped_sine_5cm_s_5cycles_up_*'))
assert len(folders)==15
errors=[]
for folder in folders:
    q=pd.read_csv(next(folder.glob('*_quest.csv')))
    data=q[['ap_displacement_m','ap_velocity_m_s','ap_acceleration_m_s2']].values
    errors.append(abs(data-np.array([stimulus(t) for t in q.stimulus_elapsed_s])).max(0))
print(np.max(errors,0))
assert np.max(errors)<1e-8
