from pathlib import Path
from natsort import natsorted
from plus_slurm import JobCluster, PermuteArgument

from cluster_jobs.ak_preproc_sens_yu import PreprocSensPipe, parse_name

data_path = Path(
    '/mnt/ceph/groups_hdd/SCCGroup/salzburg_brain_dynamics/staff/yuwen/sd_therapy/sinuhe'
)

# 全部受試者(要跑全部時取消註解,並刪掉下面手動清單)
# subject_list = natsorted({
#     parsed[0]
#     for p in data_path.glob('*/*.fif')
#     if (parsed := parse_name(p))
# })

subject_list = ['20050629hibe_krbe29']   # 先跑一個

print(len(subject_list), 'subjects')
print(subject_list)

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

job_cluster.submit(do_submit=True)