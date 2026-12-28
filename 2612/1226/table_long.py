"""被験者 x 刺激条件(1セル1条件) x 映像条件。試行数・計測日つき"""
import json, glob, re, csv, collections, os
root = os.path.join(os.path.dirname(__file__), '..', '..', 'research_sync', 'recordings', 'saved')
SC = {'dot_room': '点群室', 'corridor': '廊下', 'grid_near': '近接格子', 'train': '電車', '?': '未記録'}
def jp(c):
    c = c.replace('study_', '')
    r = re.match(r'ap_constant_(\d+)cm_s', c)
    if r: return f'等速前後並進 {r[1]} cm/s'
    r = re.match(r'ap_stepped_sine_(?:(\d+)cm_s_)?(up|down)', c)
    if r: return f'段階正弦 {r[1] or "5"} cm/s {r[2].upper()}'
    r = re.match(r'ap_single_sine_20cm_s_([\d.]+)hz_(\d+)cycles', c)
    if r: return f'単一正弦 {r[1]} Hz ×{r[2]}周期 (20 cm/s)'
    r = re.match(r'ap_([\d.]+)_([\d.]+)hz_sweep_20cm_s_5cycles_up', c)
    if r: return f'スイープUP {r[1]}→{r[2]} Hz (20 cm/s)'
    r = re.match(r'sweep(\d+)_band(\d)_(up|down)|sweep(\d+)', c)
    if c.startswith('sweep100_band'):
        r = re.match(r'sweep100_band(\d)_(up|down)', c); return f'sweep100 band{r[1]} {r[2].upper()}'
    if c == 'sweep90': return 'sweep90 (中心)'
    r = re.match(r'corridor_(pitch|roll)_(\d+)deg_s', c)
    if r: return f'廊下{"ピッチ" if r[1]=="pitch" else "ロール"}回転 {r[2]}°/s'
    if c.startswith('multicosine10'): return 'マルチコサイン10成分' + ('(等速度)' if 'equal' in c else '')
    if c.startswith('multicosine5'): return 'マルチコサイン5成分(低帯域)'
    if c == 'rest': return '静止'
    return c
rows = collections.OrderedDict()
for f in sorted(glob.glob(root + '/*/*_metadata.json')):
    b = os.path.basename(f); m = json.load(open(f, encoding='utf-8'))
    date, rest = b.split('_', 1)
    subj = 'suzuki_ta' if rest.startswith('suzuki_ta') else rest.split('_')[0]
    st = m.get('stimulus', {})
    c = st.get('condition') or re.sub(r'_\d+_metadata\.json$', '', rest.split('_', 1)[1])
    c = c.replace('study_pilot_', 'study_').replace('pilot_', '')
    env = (m.get('scene') or {}).get('environment') or (st.get('scene') or {}).get('environment') or '?'
    rows.setdefault((subj, jp(c), SC.get(env, env)), []).append(date)
order = lambda s: (s == 'seguchi', s)
out = sorted(rows.items(), key=lambda kv: (order(kv[0][0]), kv[1][0], kv[0][1]))
with open('table_long.csv', 'w', newline='', encoding='utf-8-sig') as fp:
    w = csv.writer(fp); w.writerow(['被験者', '刺激条件', '映像条件', '試行数', '計測日'])
    for (s, c, e), d in out:
        ds = sorted(set(d)); w.writerow([s, c, e, len(d), '/'.join(x[4:6]+'-'+x[6:] for x in ds)])
        print(f'| {s} | {c} | {e} | {len(d)} | {"・".join(x[4:6]+"/"+x[6:] for x in ds)} |')
