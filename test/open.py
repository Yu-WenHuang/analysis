from pathlib import Path
import mne
% matplotlib widget

mne.viz.set_browser_backend("matplotlib")

path = Path("/mnt/ceph/groups_hdd/SCCProject/neuropsychth/sdiny/MasterThesis/data/preproc_scc")

subject = "20000814sesv_oesv14"

epochs = mne.read_epochs(path / subject / "sensor-epo.fif", preload=True)
print(epochs)

epochs.plot(picks="eog", n_epochs=5, n_channels=20)