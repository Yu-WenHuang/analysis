import json
from pathlib import Path
from collections import Counter

json_path = Path('/mnt/ceph/groups_hdd/SCCGroup/salzburg_brain_dynamics/staff/yuwen/sd_therapy/approved_recordings.json')
data_path = Path('/mnt/ceph/groups_hdd/SCCGroup/salzburg_brain_dynamics/staff/yuwen/sd_therapy/sinuhe')

with open(json_path) as f:
    subjects = json.load(f)

index = {p.name: p for p in data_path.glob('*/*.fif')}

print(len(subjects), 'subjects')
print(Counter(v['alignment_mode'] for v in subjects.values()))
print('rest not null:', [k for k, v in subjects.items() if v.get('rest')])

missing = [(sid, Path(o).name)
           for sid, info in subjects.items()
           for o in info['task'] if Path(o).name not in index]
print(len(missing), 'missing files')
for m in missing:
    print(m)