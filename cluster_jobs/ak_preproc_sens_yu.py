#%%
#eog and trigger + one meg channel only
#modified the name selection criteria
#modified the path to save log file
#"audio_cutoff_hz": 80.0 align with meg audio setting
import mne
from pathlib import Path
import numpy as np
from almkanal import (
    #ICA,
    AlmKanal,
    Filter,
    StimulusSpanSpec,
    #MultiBlockMaxwell,
    StimulusEpochs,
    Resample
)
from cluster_jobs.meta_job import Job
from plus_slurm import AutomaticFilenameJob
  
from natsort import natsorted
import joblib
from EOG.EOGCleaner import EOGCleaner

from EOG.eog_utils import (
    DEFAULT_PEAK_THRESHOLD,
    DEFAULT_BLINK_REL_HEIGHT,
    DEFAULT_FIND_BLINKS,
    DEFAULT_INTERPOLATE_BLINKS,
    DEFAULT_CHECK_POLARITY,
    DEFAULT_CHECK_CHANNEL_ASSIGNMENT,
    DEFAULT_FLAT_THRESHOLD_V,
    DEFAULT_MAX_BAD_FRACTION,
)
#define conditions
import re

CONDITIONS = ('bodyscan', 'safeplace', 'podcast')
COND_RE = re.compile(
    r'^(?P<subj>.+?)(?:_condition\d)?_(?P<cond>' + '|'.join(CONDITIONS) + r')(?:_strgfix)?\.fif$'
)


def parse_name(path):
    m = COND_RE.match(path.name)
    return (m['subj'], m['cond']) if m else None

# Map audio onset triggers to stimulus files.
TRIGGERS = {
    21: "bodyscan.wav",
    22: "safeplace.wav",
    23: "podcast.wav",
}
#存檔檔名設定
import sys

class Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()
    def flush(self):
        for st in self.streams:
            st.flush()

#%%
class PreprocSensPipe(Job):
    job_data_folder = 'eog_meg_sens_epoch'

    def run(
        self,
        subject_id: str = '20050629hibe_krbe29',
        feature: str = 'envelope',
        # drift correction parameters
        hw_delay_s: float = 0.0165,
        fallback_drift_us_per_s: float = 499.0,
        # epoching parameter
        epoch_len_s: float = 5.0,
        # EOG preprocessing parameters
        peak_threshold: float = DEFAULT_PEAK_THRESHOLD,
        blink_rel_height: float = DEFAULT_BLINK_REL_HEIGHT,
        find_blinks: bool = DEFAULT_FIND_BLINKS,
        interpolate_blinks: bool = DEFAULT_INTERPOLATE_BLINKS,
        check_and_correct_eog_polarity: bool = DEFAULT_CHECK_POLARITY,
        check_and_correct_eog_channel_assignment: bool = DEFAULT_CHECK_CHANNEL_ASSIGNMENT,
        flat_threshold_v: float = DEFAULT_FLAT_THRESHOLD_V,
        max_bad_fraction: float = DEFAULT_MAX_BAD_FRACTION,
        ) -> None:

        # ---- log 同時寫進受試者資料夾 ----
        out_dir = Path(self.full_output_path).parent
        out_dir.mkdir(parents=True, exist_ok=True)
        #open log file
        log_file = open(out_dir / f'{subject_id}_preproc.log', 'w')
        #let the log file into each subject's own floder
        sys.stdout = Tee(sys.__stdout__, log_file)
        sys.stderr = Tee(sys.__stderr__, log_file)

        print("START", subject_id, flush=True)
        print("Output path:", self.full_output_path, flush=True)

        # set path
        base_path = Path(
            '/mnt/ceph/groups_hdd/SCCGroup/salzburg_brain_dynamics/staff/yuwen/sd_therapy'
        )
        data_path = base_path / 'sinuhe'
        audio_path = base_path / 'audio_data'

        # find the.fif data in each subject and also conditions
        path_list = []
        for p in natsorted(data_path.glob('*/*.fif')):
            parsed = parse_name(p)
            if parsed and parsed[0] == subject_id:
                path_list.append((p, parsed[1]))

        print(subject_id, path_list, flush=True)
        if not path_list:
            raise ValueError(f"No MEG blocks found for {subject_id}.")

        #def the end of each condition
        def make_spans(raw):
            return StimulusSpanSpec.from_events(
                raw,
                onset_trigger_to_wav=TRIGGERS,
                end_triggers=(41, 42, 43),
                stim_channel="STI101",
            )
        #do the preprocessing in each condition(.fif)
        def build_ak():
            return AlmKanal(
                steps=[
                    Filter(0.1, 40),

                    #偵測眨眼、修正極性/通道指派、內插眨眼片段
                    EOGCleaner(
                        eog_channels=('EOG001', 'EOG002'),
                        find_blinks=find_blinks,
                        interpolate_blinks=interpolate_blinks,
                        peak_threshold=peak_threshold,
                        blink_rel_height=blink_rel_height,
                        check_and_correct_eog_polarity=check_and_correct_eog_polarity,
                        check_and_correct_eog_channel_assignment=check_and_correct_eog_channel_assignment,
                        flat_threshold_v=flat_threshold_v,
                        max_bad_fraction=max_bad_fraction,
                    ),
                    Resample(100),

                    #依 trigger 找音檔、校正時間漂移、算音檔 envelope、切成 5 秒 epochs
                    StimulusEpochs(
                        gen_span_spec=make_spans,
                        base_audio_path=audio_path,
                        audio_channels=None,
                        realign_without_audio=True,
                        fallback_drift_us_per_s=fallback_drift_us_per_s,
                        feature=feature,
                        hw_delay_s=hw_delay_s,
                        on_alignment_error='raise',
                        audio_cutoff_hz=80, #align with meg oditory setting
                        alignment_kwargs={} #align with meg oditory setting
                        preserve_annotations=True, #align with meg oditory setting
                        epoch_len_s=epoch_len_s,
                    ),
                ],
            )

        epochs_by_cond = {}
        reports_by_cond = {}

        for cur_path, cond in path_list:
            print(f"=== {subject_id} condition {cond} ===", flush=True)

            if cond in epochs_by_cond:
                raise ValueError(f"Duplicate condition {cond} for {subject_id}")

            raw = mne.io.read_raw_fif(cur_path, preload=False)

            #rename channels
            for old, new, channel_type in [
                ("BIO001", "EOG001", "eog"),
                ("BIO002", "EOG002", "eog"),
                ("BIO003", "ECG003", "ecg"),
            ]:
                if old in raw.ch_names:
                    raw.set_channel_types({old: channel_type})
                    raw.rename_channels({old: new})

            raw.set_channel_types({"EOG001": "eog", "EOG002": "eog"})

            #keep an meg channel to fit almkanal setting*report 
            keep = ["EOG001", "EOG002", "ECG003", "STI101", "MEG0111"]
            raw.pick([c for c in keep if c in raw.ch_names])
            #only load the necessary channels
            raw.load_data()

            #run the job
            epochs, report = build_ak().run(raw)
            epochs_by_cond[cond] = epochs
            reports_by_cond[cond] = report
            #release memory
            del raw

        # combine three conditions in certain oreder
        order = ['bodyscan', 'safeplace', 'podcast']
        merged = None
        try:
            merged = mne.concatenate_epochs(
                [epochs_by_cond[c] for c in order if c in epochs_by_cond],
                on_mismatch='ignore',
            )
        except Exception as e:
            print(f"Could not concatenate epochs ({e}); saving per-condition only.", flush=True)

        epo_data = {
            'epochs': merged,
            'epochs_by_condition': epochs_by_cond,
        }
        joblib.dump(epo_data, self.full_output_path)
        print(f"Saved Joblib file: {self.full_output_path}", flush=True)
        print(f"Finished EOG preprocessing for {subject_id}", flush=True)
        

        
# %%
