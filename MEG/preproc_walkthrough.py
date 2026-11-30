"""MEG preprocessing and source reconstruction using AlmKanal."""

# We run one Slurm task per participant. It loads three continuous MEG
# recordings and exports sensor epochs, estimated source activity and QC
# files. A temporal response function (TRF) estimates how MEG relates to
# the audio feature at different time lags. We fit it in a later script.
import json
from pathlib import Path

# joblib saves the source output, MNE reads and writes the MEG files,
# and plus_slurm lets the launcher run TRFPipe as a cluster job.
import joblib
import mne
from plus_slurm import Job

# AlmKanal runs the ordered steps below. AlmKanalStep is the base class
# for our custom capture step. Defaults and use_defaults supply settings.
# StimulusSpanSpec describes trials. preprocessing_report writes Methods.
# The processing steps are the objects listed in steps=[...] further down.
from almkanal import (
    AlmKanal,
    AlmKanalStep,
    Defaults,
    MultiBlockMaxwell,
    Filter,
    ICA,
    Resample,
    StimulusEpochs,
    StimulusSpanSpec,
    ForwardModel,
    SpatialFilter,
    SourceReconstruction,
    preprocessing_report,
    use_defaults,
)

# Project paths. AUDIO contains the stimulus WAVs. ANATOMY is used to
# build the source model. OUTPUT has one results folder per participant.
ROOT = Path.home() / "MasterThesis"
AUDIO = ROOT / "data/audio_data"
ANATOMY = ROOT / "data/subjects_dir"
# Our manifest lists the exact task FIF paths for each participant.
# A folder can contain resting recordings, repeat takes, or both original
# and trigger-corrected versions. We select the inputs ahead of the run
# so reruns can use the same files and we can trace the results back.
# "Approved" means selected for this batch. Signal quality is checked
# separately, and diagnosis/group assignment is handled elsewhere.
MANIFEST = ROOT / "preprocessing_scc/approved_recordings.json"
OUTPUT = ROOT / "data" / "preproc_scc"

# Map audio onset triggers to stimulus files.
# The keys are audio onset codes. The values are filenames relative to
# AUDIO. The onset code selects the stimulus even if a FIF is misnamed.
TRIGGERS = {
    21: "bodyscan.wav",
    22: "safeplace.wav",
    23: "podcast.wav",
}


# Custom AlmKanal step for this project. We need a copy of the sensor
# epochs because the final pipeline output is in source space.
class CaptureSensorEpochs(AlmKanalStep):
    """Keep a copy of the sensor epochs for export."""

    # Take a separate in-memory snapshot and pass the original epochs on.
    # Both are still MNE Epochs. No extra filtering happens here.
    def run(self, data, info):
        self.epochs = data.copy()
        return {"data": data}

    # AlmKanal calls this report hook. The capture step adds no QC panel.
    def reports(self, data, report, info):
        pass


# Slurm job wrapper. The launcher supplies the participant ID when it
# calls run(). The wrapper loads inputs and saves results around AlmKanal.
class TRFPipe(Job):
    """Run MEG preprocessing and source reconstruction."""

    def run(self, subject_id: str) -> None:
        # Guard against replacing an existing output. If a prior job failed,
        # check its log and files because an existing folder can be incomplete.
        out = OUTPUT / subject_id
        if out.exists():
            raise FileExistsError(f"Output already exists: {out}")

        # The order here is the input block order, which may differ from the
        # experimental presentation order. Check recording times for that.
        # The length check counts paths. The event codes identify the conditions.
        paths = json.loads(MANIFEST.read_text())[subject_id]["task"]
        if len(paths) != 3:
            raise ValueError(f"Expected three recordings, found {len(paths)}")

        # MNE input preparation. Each FIF is loaded as a continuous Raw object
        # with channels by time samples and metadata such as sampling rate and
        # sensor geometry. preload=True reads samples into memory. Append each
        # block to the list so Maxwell filtering can still treat them separately.
        raw_list = []
        for path in paths:
            raw = mne.io.read_raw_fif(path, preload=True)

            # Some files use generic BIO labels. Change the channel types and names
            # so ICA can recognise two eye references (EOG) and one heart reference
            # (ECG). This branch assumes BIO001 and BIO002 are present when BIO003
            # is present. It preserves the recorded signal values.
            if "BIO003" in raw.ch_names:
                raw.set_channel_types({
                    "BIO001": "eog",
                    "BIO002": "eog",
                    "BIO003": "ecg",
                })
                raw.rename_channels({
                    "BIO001": "EOG001",
                    "BIO002": "EOG002",
                    "BIO003": "ECG003",
                })

            raw_list.append(raw)

        # Callback used by the AlmKanal StimulusEpochs step. It reads STI101
        # and returns a StimulusSpanSpec with sample boundaries and WAV names.
        # 21/41 = Bodyscan, 22/42 = Safe Place, 23/43 = Podcast. The end codes
        # mark the transition to questions. The start codes select the WAV.
        # This callback describes the segments without cutting the data itself.
        def make_spans(raw):
            return StimulusSpanSpec.from_events(
                raw,
                onset_trigger_to_wav=TRIGGERS,
                end_triggers=(41, 42, 43),
                stim_channel="STI101",
            )

        # Set lab defaults while constructing the pipeline. Steps such as
        # Filter() use settings even when the parentheses are empty. Check
        # history.json for the settings actually recorded in a completed run.
        with use_defaults(Defaults.salzburg_trf()):
            # Keep a reference to this step so we can retrieve its epoch copy after
            # the full pipeline has finished.
            sensor_epochs = CaptureSensorEpochs()
            # AlmKanal pipeline setup. Constructing this object defines the order
            # and channel picks. The data are processed when pipeline.run is called.
            pipeline = AlmKanal(
                steps=[
                    # AlmKanal step 1 (built-in) | MultiBlockMaxwell
                    # Input: three continuous Raw blocks at the input sampling rate.
                    # It uses signal space separation (SSS) to reduce external interference
                    # and puts the blocks at a common head position before joining them.
                    # Output: one continuous Raw. The number of independent MEG signal
                    # dimensions can drop even when the number of MEG channels stays high.
                    # Look for bad/flat channels and SSS components in the Slurm log.
                    MultiBlockMaxwell(),
                    # AlmKanal step 2 (built-in) | Filter
                    # Input: the joined continuous Raw. The temporal band-pass attenuates
                    # slow drift and frequencies above the analysis band. The low-pass
                    # also prepares the signal for downsampling.
                    # Output: continuous Raw on the same sample grid, with filtered values
                    # in the selected channels. Check the actual cutoffs in history.json.
                    Filter(),
                    # AlmKanal step 3 (built-in) | ICA
                    # Input: filtered continuous Raw. Independent component analysis
                    # separates mixed signals. The configured artefact detector looks for
                    # components related to signals such as blinks and heartbeats. AlmKanal
                    # then reconstructs the MEG after excluding flagged components.
                    # Output: continuous Raw on the same pipeline sample grid, with the
                    # artefact correction applied. Inspect the exclusions in the report.
                    ICA(),
                    # AlmKanal step 4 (built-in) | Resample
                    # Input: cleaned continuous Raw. Downsample to reduce data volume and
                    # give MEG and audio features a shared sample grid for later modelling.
                    # Output: continuous Raw at 100 Hz, with one sample every 10 ms.
                    # Event timing after resampling is limited by that grid.
                    Resample(100),
                    # AlmKanal step 5 (built-in) | StimulusEpochs
                    # Input: continuous Raw, the trigger spans and the stimulus WAVs.
                    # Attach the WAV envelope, which tracks changes in audio amplitude,
                    # and split each marked segment into non-overlapping windows.
                    # The fixed Salzburg hardware delay is used here. audio_channels=None
                    # disables alignment to recorded audio. realign_without_audio=False
                    # disables correction based on assumed drift. Check acoustic timing
                    # separately when interpreting small latency differences.
                    # Output: MNE Epochs, arranged as epochs x channels x time samples.
                    # In the completed main run each window had 500 samples at 100 Hz
                    # (5 seconds), with an envelope channel and condition/trigger metadata.
                    StimulusEpochs(
                        gen_span_spec=make_spans,
                        base_audio_path=AUDIO,
                        audio_channels=None,
                        realign_without_audio=False,
                    ),
                    # AlmKanal step 6 (custom) | CaptureSensorEpochs
                    # Input and onward output: the same sensor Epochs. Keep a copy in memory
                    # at this point so the sensor export precedes the source-model steps.
                    # The copy is saved after pipeline.run returns.
                    sensor_epochs,
                    # AlmKanal step 7 (built-in) | ForwardModel
                    # Input: sensor Epochs and the files for the head model. Calculate which
                    # sensor pattern a source at a given location and orientation would make.
                    # Output: the pipeline still carries sensor Epochs, with a forward
                    # solution available for the next steps. Check which anatomy was used
                    # before describing it as an individual MRI.
                    ForwardModel(
                        subject_id=subject_id,
                        subjects_dir=ANATOMY,
                    ),
                    # AlmKanal step 8 (built-in) | SpatialFilter
                    # Input: sensor Epochs and the forward solution. Compute covariance
                    # information and build the LCMV beamformer. It combines sensor signals
                    # to estimate activity at a target location while suppressing interference.
                    # Output: the data are still sensor Epochs. The beamformer weights and
                    # covariance information are available for source reconstruction.
                    # The main batch reported an ad-hoc noise covariance. See the log for
                    # the rank actually used, which is the number of MEG dimensions the
                    # filter treats as independent. See the report for the covariance plots.
                    SpatialFilter(),
                    # AlmKanal step 9 (built-in) | SourceReconstruction
                    # Input: sensor Epochs and the beamformer from the preceding step.
                    # Apply the weights to estimate time courses at modelled brain locations.
                    # Output: source-space time courses indexed by location and time, for
                    # the epoched data. These are estimates based on the MEG and head model.
                    SourceReconstruction(),
                ],
                # Pipeline-wide channel selection. Keep MEG for analysis, EOG and ECG
                # for ICA, trigger channels for epoching, and miscellaneous channels
                # used by the workflow. EEG channels are excluded. The envelope is
                # added from the WAV later, during stimulus epoching.
                pick_params={
                    "meg": True,
                    "eog": True,
                    "ecg": True,
                    "eeg": False,
                    "stim": True,
                    "misc": True,
                },
            )

        # Run the configured steps. source is the final data object, and report
        # is the MNE quality-control report collected across the steps.
        source, report = pipeline.run(raw_list)

        # File export. Create the results folder after the pipeline returns.
        # The writes below happen one at a time. Check all five outputs after
        # a job. An early file can exist even if writing a later one failed.
        out.mkdir(parents=True, exist_ok=False)
        # source.joblib holds the source-space data for later modelling.
        # Load it with joblib only from a trusted project export.
        joblib.dump(source, out / "source.joblib")
        # history.json records pipeline settings and processing information.
        # Use it together with the Slurm log to check what happened in this run.
        pipeline.generate_json(str(out / "history.json"))
        # report.html is for visual QC. Open it to inspect the available plots,
        # for example the ICA diagnostics and the covariance matrices.
        report.save(out / "report.html", overwrite=True)

        # AlmKanal reporting helper. Generate methods.md from history.json.
        # Review the draft and add decisions made outside the pipeline.
        preprocessing_report(
            files=[out / "history.json"],
            out_path=out / "methods.md",
        )

        # sensor-epo.fif is where to start for sensor TRFs. It stores the copied
        # Epochs with the audio envelope and trial metadata. Check the sensor
        # types, sampling rate, condition counts and envelope before modelling.
        # Keep any linked FIF parts with the main file if MNE splits the export.
        sensor_epochs.epochs.save(out / "sensor-epo.fif", fmt="double", overwrite=False)
