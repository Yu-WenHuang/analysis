%matplotlib widget
import mne
mne.viz.set_browser_backend("matplotlib")

path = "/mnt/ceph/groups_hdd/SCCGroup/salzburg_brain_dynamics/staff/yuwen/sd_therapy/sinuhe/250108/"

%try_strg first  
raw_strg = mne.io.read_raw_fif(path + "20050629hibe_krbe29_condition1_bodyscan_strgfix.fif", preload=True)
print(raw_strg)


%channel types'eog', 'ecg', 'ias', 'mag', 'grad', 'misc', 'stim', 'syst'
print(raw_strg.get_channel_types(unique=True, only_data_chs=False))

%plot all the cahnnels
raw_strg.copy().plot(start=10, duration=10, n_channels=20)

%plot just the one we picked
raw_strg.copy().pick("mag").plot(start=10, duration=10, n_channels=20)

