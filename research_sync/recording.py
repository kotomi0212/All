"""Acquisition CSV export only. No COM estimation, filtering, or FRF analysis."""
import base64
import csv
import hashlib
import math
import json
from pathlib import Path
import numpy as np
from . import PC_TIMED_SCENES
from .event_log import read_events
from .clocks import fit_clock,to_pc
from .raw_decode import decode_payload,force_engineering

HEAD_FIELDS=['head_x_m','head_y_m','head_z_m','head_qx','head_qy','head_qz','head_qw',
             'head_yaw_deg','head_pitch_deg','head_roll_deg']

def head_values(head):
    # Intrinsic Y-X-Z Euler angles, right-handed WebXR local-floor axes.
    x,y,z,w=head[3:]
    pitch=math.asin(max(-1.,min(1.,2*(w*x-y*z))))
    if abs(math.cos(pitch))<1e-6:
        yaw=math.atan2(2*(w*y-x*z),1-2*(y*y+z*z))
        roll=0.
    else:
        yaw=math.atan2(2*(x*z+w*y),1-2*(x*x+y*y))
        roll=math.atan2(2*(x*y+w*z),1-2*(x*x+z*z))
    return [*head,math.degrees(yaw),math.degrees(pitch),math.degrees(roll)]

def export_recording(events,trial_id,output,raw_directory=None,reason='unknown'):
    records=read_events(events)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    frames=[r['payload'] for r in records if r['kind']=='frame' and r['payload']['trial_id']==trial_id]
    session_stimulus=next(r['stimulus'] for r in records if r['kind']=='session')
    commands=[r for r in records if r.get('trial_id')==trial_id and r['kind'] in ('command_start','command_stop')]
    stimulus=next((c['stimulus'] for c in commands if c['kind']=='command_start' and 'stimulus' in c),session_stimulus)
    ar=stimulus.get('condition')=='passthrough_ar'
    roll_fields=['roll_deg','roll_deg_s'] if stimulus.get('waveform')=='corridor_roll' else []
    if stimulus.get('waveform')=='corridor_pitch_pair':roll_fields=['pitch_deg','pitch_deg_s']
    received=[i for i,r in enumerate(records) if r['kind']=='received' and r['payload']['trial_id']==trial_id]
    model=None;probes=[]
    if received:
        previous=[i for i,r in enumerate(records[:received[0]]) if r['kind']=='connected' and r.get('role')=='quest']
        left=previous[-1] if previous else 0
        next_conn=[i for i in range(received[0]+1,len(records)) if records[i]['kind']=='connected' and records[i].get('role')=='quest']
        right=next_conn[0] if next_conn else len(records)
        probes=[r['payload'] for r in records[left:right] if r['kind']=='probe']
        try:model=fit_clock(probes)
        except ValueError:pass
    with (output/'quest.csv').open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['trial_id','quest_time_s','pc_mapped_time_s','stimulus_elapsed_s','ap_displacement_m','ap_velocity_m_s','ap_acceleration_m_s2','application_state','visual_condition','fixation_anchor_x_m','fixation_anchor_y_m','fixation_anchor_z_m',*roll_fields,*(HEAD_FIELDS if ar else [])])
        for f in frames:
            pc=float(to_pc(f['q_apply_s'],model)) if model else ''
            writer.writerow([trial_id,f['q_apply_s'],pc,f['elapsed_s'],f['ap_m'],f['ap_m_s'],f['ap_m_s2'],f['state'],f.get('condition','multicosine'),*(f.get('fixation_anchor') or ['','','']),*(f.get(k,'') for k in roll_fields),*(head_values(f['head']) if ar else [])])
    with (output/'clock_probes.csv').open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['trial_id','quest_send_s','pc_receive_s','pc_send_s','quest_receive_s'])
        writer.writerows([trial_id,*[p[k] for k in ('q1','p2','p3','q4')]] for p in probes)
    summary=dict(trial_id=trial_id,termination=reason,quest_frames=len(frames),quest_clock=model,
        pc_time_basis='Windows QPC / Python perf_counter seconds',scene=stimulus.get('scene',session_stimulus.get('scene')),
        processing='Acquisition CSV export only; no filters, COM or FRF',
        events_file=str(Path(events).resolve()),combalance_samples=0,
        timing_validation='Quest clock mapped to PC. Force samples retain PC receipt times; acquisition latency not independently calibrated.')
    summary['pc_commands']=commands
    height=next((r for r in records if r['kind']=='trial_height' and r['trial_id']==trial_id),None)
    if height:
        stimulus=dict(stimulus,eye_height_m=height['height_m'],eye_height_q_s=height['q_s'])
    summary['stimulus']=stimulus
    summary['participant']=next((c.get('participant') for c in commands if c['kind']=='command_start'),None)
    if raw_directory is not None:
        raw_directory=Path(raw_directory);parameter_path=raw_directory/'device_parameters.json';raw_path=raw_directory/'raw_blocks.jsonl'
        if parameter_path.exists() and raw_path.exists():
            params=json.loads(parameter_path.read_text(encoding='utf-8'));batch=int(params['Matome']);fs=float(params['Frequency'])
            blocks=[json.loads(line) for line in raw_path.read_text().splitlines()]
            payloads=[b for b in blocks if b['kind']=='raw_block']
            if [b['block_index'] for b in payloads]!=list(range(len(payloads))):raise ValueError('Noncontiguous raw block indices')
            summary.update(raw_directory=str(raw_directory.resolve()),device_parameters=params,
                raw_sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest(),batch_samples=batch,sampling_hz=fs)
            sample_slope=1.;sample_origin=None
            if payloads:
                nominal=(np.arange(len(payloads))*batch+batch-1)/fs
                receipt=np.array([b['pc_after_read_s'] for b in payloads])
                sample_origin=float(np.min(receipt-nominal))
                if nominal[-1]-nominal[0]>3:
                    use=(nominal>nominal[0]+1)&(nominal<nominal[-1]-1)
                    initial=np.polyfit(nominal[use],receipt[use],1);residual=receipt-np.polyval(initial,nominal);chosen=[]
                    for second in np.unique(nominal[use].astype(int)):
                        group=np.flatnonzero(use&(nominal.astype(int)==second));chosen.append(group[np.argmin(residual[group])])
                    if len(chosen)>=3:sample_slope,sample_origin=map(float,np.polyfit(nominal[chosen],receipt[chosen],1))
            summary['force_sample_clock_estimate']=dict(method='lower-envelope affine fit of block receipt times; provisional',
                slope=sample_slope,intercept_pc_s=sample_origin,absolute_acquisition_latency_s=None,independently_validated=False)
            with (output/'combalance.csv').open('x',encoding='utf-8-sig',newline='') as stream:
                writer=csv.writer(stream);writer.writerow(['trial_id','sample_index','sample_elapsed_s','sampling_hz','pc_before_block_read_s','pc_after_block_read_s','pc_estimated_sample_time_s','pc_acquisition_time_s','timestamp_quality',
                    'sensor_Fx_N','sensor_Fy_N','sensor_Fz_N','sensor_Mx_Nm','sensor_My_Nm','sensor_Mz_Nm',
                    *['force_adc_'+str(k) for k in range(12)],*['onboard_imu_count_'+str(k) for k in range(7)],*['external_imu_count_'+str(k) for k in range(7)]])
                index=0
                for b in payloads:
                    adc,imu,external=decode_payload(base64.b64decode(b['base64'],validate=True),batch);force=force_engineering(adc,params)
                    for j in range(batch):
                        writer.writerow([trial_id,index,index/fs,fs,b['pc_before_read_s'],b['pc_after_read_s'],sample_slope*index/fs+sample_origin,'','receipt_fit_unvalidated',*force[j],*adc[j],*imu[j],*external[j]]);index+=1
                summary['combalance_samples']=index
            summary['capture_end']=next((b for b in reversed(blocks) if b['kind']=='capture_stop'),None)
            summary['force_coordinates']='Native manufacturer sensor axes, before AP remapping. Device coefficients applied; no software filter.'
    if ar:
        times=[f['elapsed_s'] for f in frames]
        summary['head_tracking']=dict(source='WebXR viewer pose at XR frame time',axes='local-floor: +X right, +Y up, -Z forward',
            rotation='intrinsic YXZ degrees: yaw left+, pitch up+, roll left+; quaternion XYZW',
            frames=len(times),max_gap_s=max((b-a for a,b in zip(times,times[1:])),default=None),
            first_s=times[0] if times else None,last_s=times[-1] if times else None)
    if stimulus.get('condition') in ('static_vr','passthrough_ar',*PC_TIMED_SCENES):
        if stimulus['condition'] in PC_TIMED_SCENES:
            summary['timing_validation']='PC scheduled start. Force sample times estimated from receipt timestamps; acquisition latency uncalibrated.'
        if reason=='complete' and summary['combalance_samples']:
            start=next(c['scheduled_pc_s'] for c in commands if c['kind']=='command_start')
            summary['standing_samples']=export_standing(output,start,stimulus['duration_s'])
    if ar and reason=='complete':
        force_count=summary.get('standing_samples',0)
        expected=summary.get('sampling_hz',0)*stimulus['duration_s']
        summary['ar_incomplete']=not (model and times and times[0]<=.25 and times[-1]>=99.75
            and all(0<b-a<=.25 for a,b in zip(times,times[1:]))
            and expected>0 and abs(force_count-expected)<=max(2,.002*expected))
        if summary['ar_incomplete']:summary['termination']='incomplete-ar'
    from .imu_quality import external_imu_quality
    imu_quality=external_imu_quality(output/'combalance.csv')
    transitions=[dict(status=r['status'],pc_monotonic_s=r['pc_monotonic_s']) for r in records
                 if r['kind']=='imu_signal_status' and r.get('trial_id')==trial_id]
    if transitions:
        imu_quality['live_transitions']=transitions
        if not imu_quality['warning'] and any(t['status'] != 'receiving' for t in transitions):
            imu_quality['warning']='計測中に頭部IMUの信号を確認できない区間がありました。'
    summary['external_imu_quality']=imu_quality
    from .named_recording import estimate_weight
    summary['weight_estimate']=estimate_weight(output,summary)
    (output/'metadata.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    return summary


def export_standing(output,start,duration):
    # Preserve the full acquisition (including the baseline used for weight).
    count=0
    with (output/'combalance.csv').open(encoding='utf-8-sig',newline='') as source, \
         (output/'standing_100s.csv').open('x',encoding='utf-8-sig',newline='') as dest:
        rows=csv.reader(source)
        fields=next(rows)
        time_index=fields.index('pc_estimated_sample_time_s')
        writer=csv.writer(dest)
        writer.writerow(['standing_elapsed_s',*fields])
        for row in rows:
            elapsed=float(row[time_index])-start
            if 0<=elapsed<duration:
                writer.writerow([elapsed,*row])
                count+=1
    return count
