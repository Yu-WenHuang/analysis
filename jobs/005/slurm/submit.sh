#!/bin/bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=19073
#SBATCH --array=1-1
#SBATCH --time=120
#SBATCH --output=/mnt/ceph/groups_ssd/SCCGroup/salzburg_brain_dynamics/yuwen/analysis/jobs/005/log/out_%a.log
#SBATCH --export=NONE

echo "Executing Job $SLURM_JOB_ID on $SLURMD_NODENAME"
/mnt/ceph/groups_ssd/SCCGroup/salzburg_brain_dynamics/yuwen/analysis/.pixi/envs/default/bin/python /mnt/ceph/groups_ssd/SCCGroup/salzburg_brain_dynamics/yuwen/analysis/jobs/005/slurm/runner.py