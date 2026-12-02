from datetime import datetime
from pathlib import Path
from natsort import natsorted
from plus_slurm import JobCluster, PermuteArgument

from cluster_jobs.ak_preproc_sens_yu import PreprocSensPipe, parse_name  # parse_name 要放在 Job 檔案裡


# %% subject list
data_path = Path(
    '/mnt/ceph/groups_hdd/SCCGroup/salzburg_brain_dynamics/staff/yuwen/sd_therapy/sinuhe'
)

# 依檔名 {subject_id}_condition[1-3]_..._strgfix.fif 自動抓 subject
# subject_list = natsorted({
#     parsed[0]
#     for p in data_path.glob('*/*.fif')
#     if (parsed := parse_name(p))
# })

# 想只跑部分 subject 時,改用手動清單:
subject_list = ['20050629hibe_krbe29']

print(len(subject_list), 'subjects')
print(subject_list)


run_name = datetime.now().strftime('eog_preproc_%Y%m%d_%H%M')
jobs_root = '/mnt/ceph/groups_hdd/SCCGroup/salzburg_brain_dynamics/staff/yuwen/sd_therapy/job'

# %% cluster
job_cluster = JobCluster(
    required_ram='8G',
    request_time=60 * 3,
    request_cpus=4,
    jobs_dir='/mnt/ceph/groups_ssd/SCCGroup/salzburg_brain_dynamics/yuwen/analysis/jobs_eog_preproc',
    python_bin='/mnt/ceph/groups_ssd/SCCGroup/salzburg_brain_dynamics/yuwen/analysis/.pixi/envs/default/bin/python',
)

job_cluster.add_job(
    PreprocSensPipe,
    subject_id=PermuteArgument(subject_list),
    feature='envelope',
    epoch_len_s=5.0,
)

# %% submit
# 存一份「task 編號 → subject」對照表,之後找 log 最方便 
# 先 False 確認 job 數量(應等於 subject 數),沒問題再改 True
jobs_dir = Path(jobs_root) / run_name
jobs_dir.parent.mkdir(parents=True, exist_ok=True)

job_cluster.submit(do_submit=True)

jobs_dir.mkdir(parents=True, exist_ok=True)
with open(jobs_dir / 'subject_map.txt', 'w') as f:
    for i, s in enumerate(subject_list, start=1):
        f.write(f'{i}\t{s}\n')
# %%
