import joblib

d = joblib.load(
    '/mnt/ceph/groups_hdd/SCCGroup/salzburg_brain_dynamics/staff/yuwen/sd_therapy/eog_meg_sens_epoch/20050629hibe_krbe29/20050629hibe_krbe29__feature_envelope__epoch_len_s_5.0.dat'
)

print(d.keys())                      # 'epochs', 'epochs_by_condition'
print(type(d['epochs']))             # 合併後；失敗的話是 None
print(d['epochs_by_condition'].keys())   # 各 condition