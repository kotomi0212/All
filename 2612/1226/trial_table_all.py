"""saved/ 全試行の 被験者 x 刺激条件 x 映像条件 集計"""
import json, glob, re, csv, collections, os
root = os.path.join(os.path.dirname(__file__), '..', '..', 'research_sync', 'recordings', 'saved')
rows = collections.OrderedDict()
for f in sorted(glob.glob(root + '/*/*_metadata.json')):
    b = os.path.basename(f)
    m = json.load(open(f, encoding='utf-8'))
    date, rest = b.split('_', 1)
    subj = 'suzuki_ta' if rest.startswith('suzuki_ta') else rest.split('_')[0]
    st = m.get('stimulus', {})
    cond = st.get('condition') or re.sub(r'_\d+_metadata\.json$', '', rest.split('_', 1)[1])
    cond = cond.replace('study_pilot_', '').replace('pilot_', '')
    sc = m.get('scene', {}) or {}
    env = sc.get('environment') or (st.get('scene') or {}).get('environment') or '?'
    n = re.search(r'_(\d+)_metadata', b).group(1)
    rows.setdefault((date, subj, cond, env), []).append(n)
out = os.path.join(os.path.dirname(__file__), 'trial_table_all.csv')
with open(out, 'w', newline='', encoding='utf-8-sig') as fp:
    w = csv.writer(fp); w.writerow(['計測日', '被験者', '刺激条件', '映像条件', '試行数', '試行番号'])
    for (d, s, c, e), v in rows.items():
        w.writerow([d, s, c, e, len(v), f'{v[0]}-{v[-1]}' if len(v) > 1 else v[0]])
print(len(rows), sum(len(v) for v in rows.values()))
for (d, s, c, e), v in rows.items(): print(d, s, c, e, len(v), sep=' | ')
