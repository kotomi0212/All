"""Report raw external channel availability, never invent calibrated IMU axes."""
import base64
import csv
import json
from pathlib import Path
from .raw_decode import external_imu_samples

SIGNAL_TIMEOUT_S = 1.5


class ExternalImuStream:
    """Inspect newly written ComBalance blocks using their PC receipt clock."""

    def __init__(self, path, batch):
        self.path = path
        self.batch = batch
        self.offset = 0
        self.last_block_s = None
        self.last_nonzero_s = None
        self.last_change_s = None
        self.previous = None

    def poll(self, now):
        with self.path.open('rb') as stream:
            stream.seek(self.offset)
            for line in stream:
                if not line.endswith(b'\n'):
                    break
                self.offset += len(line)
                block = json.loads(line)
                if block['kind'] != 'raw_block':
                    continue
                time_s = block['pc_after_read_s']
                self.last_block_s = time_s
                payload = base64.b64decode(block['base64'], validate=True)
                for row in external_imu_samples(payload, self.batch):
                    if not row.any():
                        continue
                    self.last_nonzero_s = time_s
                    values = tuple(row)
                    if self.previous is not None and values != self.previous:
                        self.last_change_s = time_s
                    self.previous = values
        if self.last_block_s is None or now - self.last_block_s > SIGNAL_TIMEOUT_S:
            return 'no_data'
        if self.last_nonzero_s is None or now - self.last_nonzero_s > SIGNAL_TIMEOUT_S:
            return 'all_zero'
        if self.last_change_s is None or now - self.last_change_s > SIGNAL_TIMEOUT_S:
            return 'constant'
        return 'receiving'

def external_imu_quality(path):
    path=Path(path);count=0;nonzero=0;minimum=[None]*7;maximum=[None]*7
    if not path.exists():return dict(status='not_recorded',samples=0,warning='頭部IMUデータなし')
    with path.open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            try:values=[int(row[f'external_imu_count_{k}']) for k in range(7)]
            except (ValueError,KeyError):continue
            count+=1;nonzero+=any(v!=0 for v in values)
            for k,v in enumerate(values):minimum[k]=v if minimum[k] is None else min(minimum[k],v);maximum[k]=v if maximum[k] is None else max(maximum[k],v)
    status='not_recorded' if not count else 'all_zero' if not nonzero else 'constant' if minimum==maximum else 'raw_signal_present_unvalidated'
    warnings=dict(not_recorded='頭部IMUデータなし',all_zero='外部IMUの7chが全サンプル0です。頭部応答として使用しないでください。',constant='外部IMUが全期間一定です。接続・有効化・データ形式を確認してください。')
    return dict(status=status,samples=count,nonzero_samples=nonzero,channel_min=minimum,channel_max=maximum,warning=warnings.get(status),
        calibration='Raw counts only. Channel identities, physical units, orientation and gravity correction are not validated.')
