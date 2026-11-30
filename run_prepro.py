from pathlib import Path
from natsort import natsorted
from plus_slurm import JobCluster, PermuteArgument

from cluster_jobs.ak_preproc_sens_yu import PreprocSensPipe

# %% subject list
data_path = Path(
    '/mnt/ceph/groups_hdd/SCCGroup/salzburg_brain_dynamics/staff/yuwen/sd_therapy/sinuhe'
)

# 依檔名 {subject_id}_condition[1-3]_..._strgfix.fif 自動抓 subject
subject_list = natsorted({
    p.name.split('_condition')[0]
    for p in data_path.glob('*/*_condition[1-3]_*_strgfix.fif')
})

# 想只跑部分 subject 時,改用手動清單:
# subject_list = ['20050629hibe_krbe29']

print(len(subject_list), 'subjects')
print(subject_list)

# %% cluster
job_cluster = JobCluster(
    required_ram='10G',    # 只留 EOG,資料很小;跑完看 MaxRSS 再調
    request_time=60 * 3,        # 分鐘,先給 3 小時
    request_cpus=4,
    # qos='high_prio',
    python_bin='/mnt/ceph/groups_ssd/SCCGroup/salzburg_brain_dynamics/yuwen/analysis/.pixi/envs/default/bin/python',
)

job_cluster.add_job(
    PreprocSensPipe,
    subject_id=PermuteArgument(subject_list),
    feature='envelope',
    epoch_len_s=5.0,
)

# %% submit
# 先 False 確認 job 數量(應等於 subject 數),沒問題再改 True
job_cluster.submit(do_submit=True)