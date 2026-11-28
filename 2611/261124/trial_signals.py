"""Shared, pre-regression signals used by Bode and PSD analyses."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

SOURCE=Path(__file__).resolve().parents[2]/'research_sync'
PRIOR=SOURCE/'results/equal_velocity_20261124'

def load_trial(subject):
    folder=SOURCE/'recordings/saved'/f'20261124_{subject}_100s_multicosine10_equal_velocity_001'
    paths=dict(quest=folder/f'{folder.name}_quest.csv',
               force=folder/f'{folder.name}_combalance.csv',
               metadata=folder/f'{folder.name}_metadata.json',
               head=PRIOR/'gravity_correction'/f'{subject}_gravity_corrected.csv')
    q=pd.read_csv(paths['quest']);b=pd.read_csv(paths['force']);head=pd.read_csv(paths['head'])
    meta=json.loads(paths['metadata'].read_text(encoding='utf-8-sig'))
    if meta['termination']!='complete':raise ValueError(f'Incomplete trial: {folder.name}')
    mass=meta['weight_estimate']['body_mass_kg'];height=meta['participant']['height_cm']/100
    mb=.978*mass;lb=.513*height;jb=.0473*mass*height**2
    coefficient=jb/(mb*lb)+.039*height+lb
    origin_below=-float(meta['device_parameters']['FpAz0'])
    # Same heel-drop facing; OEM AP mapping and contact-origin correction.
    x=(b.sensor_Mx_Nm-(origin_below+coefficient)*b.sensor_Fy_N)/(mb*9.80665)
    if np.any(np.diff(q.pc_mapped_time_s)<=0) or np.any(np.diff(b.pc_estimated_sample_time_s)<=0):
        raise ValueError('Nonmonotonic source timestamps')
    elapsed=np.interp(b.pc_estimated_sample_time_s,q.pc_mapped_time_s,q.stimulus_elapsed_s,left=np.nan,right=np.nan)
    return dict(trial=folder.name,subject=subject,quest=q,metadata=meta,paths=paths,
        raw_elapsed_s=elapsed,
        signals=dict(head_acceleration=(head.stimulus_elapsed_s.to_numpy(),head.corrected_accel_tau30_m_s2.to_numpy()),
                     com_displacement=(elapsed,x.to_numpy())),
        units=dict(head_acceleration='m/s^2',com_displacement='m'),
        core_interval_s=meta['stimulus']['analysis_interval_s'])
