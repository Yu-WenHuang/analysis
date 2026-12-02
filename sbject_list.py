import json
from pathlib import Path

with open('/mnt/ceph/groups_hdd/SCCGroup/salzburg_brain_dynamics/staff/yuwen/sd_therapy/approved_recordings.json') as f:
    subjects = json.load(f)

data_path = Path('/mnt/ceph/groups_hdd/SCCGroup/salzburg_brain_dynamics/staff/yuwen/sd_therapy/sinuhe')

# 建一個「檔名 -> 實際路徑」的索引（掃一次就好）
index = {p.name: p for p in data_path.glob('*/*.fif')}

def get_task_files(subject_id):
    """回傳 [(實際路徑, 條件名稱), ...]；找不到的檔案會報錯"""
    out = []
    for orig in subjects[subject_id]['task']:
        name = Path(orig).name
        if name not in index:
            raise FileNotFoundError(f"{subject_id}: {name} not found under {data_path}")
        parsed = parse_name(index[name])      # → (subject_id, 'bodyscan')
        out.append((index[name], parsed[1]))
    return out