"""被験者 x 刺激条件 x 映像条件 の試行数表 (saved/ のmetadata.jsonから集計, 12/15以降)"""
import json, glob, re, csv, collections, os
root = os.path.join(os.path.dirname(__file__), '..', '..', 'research_sync', 'recordings', 'saved')
rows = collections.OrderedDict()
for f in sorted(glob.glob(root + '/2026121[5-9]*/*_metadata.json') + glob.glob(root + '/202612[23]*/*_metadata.json')):
    b = os.path.basename(f)
    m = json.load(open(f, encoding='utf-8'))
    date, rest = b.split('_', 1)
    subj = 'suzuki_ta' if rest.startswith('suzuki_ta') else rest.split('_')[0]
    cond = m['stimulus']['condition'].replace('study_pilot_', '').replace('pilot_', '')
    env = m['scene']['environment']
    n = re.search(r'_(\d+)_metadata', b).group(1)
    rows.setdefault((subj, cond, env), []).append((date, n, m['stimulus']['duration_s']))
out = os.path.join(os.path.dirname(__file__), 'trial_table.csv')
with open(out, 'w', newline='', encoding='utf-8-sig') as fp:
    w = csv.writer(fp)
    w.writerow(['被験者', '刺激条件', '映像条件', '計測日', '試行数', '試行番号', '刺激時間_s'])
    for (s, c, e), v in rows.items():
        w.writerow([s, c, e, v[0][0], len(v), f'{v[0][1]}-{v[-1][1]}', round(v[0][2], 1)])
print(open(out, encoding='utf-8-sig').read())
