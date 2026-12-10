#!/usr/bin/env python
# coding=utf-8

import pytest
import numpy as np
import mne
from hypyp import utils
from hypyp.signal.synthetic_signal import SyntheticSignal
from hypyp.wavelet.implementations.pywavelets_wavelet import ComplexMorletWavelet


def get_fake_raw():
    sfreq = 100
    duration = 10
    n_channels = 5
    n_samples = int(sfreq * duration)
    data = np.random.randn(n_channels, n_samples)
    ch_names = [f"Foo {i}" for i in range(n_channels)]
    ch_types = ["eeg"] * n_channels
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=ch_types)
    raw = mne.io.RawArray(data, info)
    return raw


def test_task_with_onset_event_id():
    task = utils.Task("my_task", onset_event_id=1, offset_event_id=1)
    assert task.name == "my_task"
    assert task.is_event_based == True
    assert task.is_time_based == False


def test_task_with_onset_time():
    task = utils.Task("my_task", onset_time=1, duration=10)
    assert task.name == "my_task"
    assert task.is_event_based == False
    assert task.is_time_based == True


def test_epochs_per_task():
    raw = get_fake_raw()
    # Define events using annotations (e.g., at 2s, 5s, and 8s with a duration of 0s)
    onsets = [2, 5, 8, 9]
    durations = [0, 0, 0, 0]
    descriptions = np.arange(1, len(onsets) + 1)
    raw.set_annotations(
        mne.Annotations(onset=onsets, duration=durations, description=descriptions)
    )

    tasks = [
        utils.Task("task1", onset_event_id=1, offset_event_id=2),
        utils.Task("rest", onset_event_id=2, offset_event_id=3),
        utils.Task("task2", onset_event_id=3, offset_event_id=4),
    ]

    all_epochs = utils.epochs_from_tasks(raw, tasks)
    assert len(all_epochs) == len(tasks)
    assert all_epochs[0].tmax == pytest.approx(3)
    assert all_epochs[2].tmax == pytest.approx(1)


def test_epochs_recurring_task():
    raw = get_fake_raw()
    onsets = [2, 5, 6, 9]
    durations = [0, 0, 0, 0]
    descriptions = [1, 2, 1, 2]
    raw.set_annotations(
        mne.Annotations(onset=onsets, duration=durations, description=descriptions)
    )

    tasks = [
        utils.Task("task1", onset_event_id=1, offset_event_id=2),
    ]

    all_epochs = utils.epochs_from_tasks(raw, tasks)
    assert len(all_epochs) == 1
    assert len(all_epochs[0]) == 2


def test_epochs_recurring_task_crop_time():
    raw = get_fake_raw()
    onsets = [2, 5, 6, 7]  # Have the 2nd task occurence shorter than first one
    durations = [0, 0, 0, 0]
    descriptions = [1, 2, 1, 2]
    raw.set_annotations(
        mne.Annotations(onset=onsets, duration=durations, description=descriptions)
    )

    tasks = [
        utils.Task("task1", onset_event_id=1, offset_event_id=2),
    ]

    all_epochs = utils.epochs_from_tasks(raw, tasks)
    epochs = all_epochs[0]
    # The epochs time should match the shortest epoch
    assert len(epochs.times) >= 100
    assert len(epochs.times) < 200


def test_task_start_end_combinaison():
    raw = get_fake_raw()
    # Define events using annotations (e.g., at 2s, 5s, and 8s with a duration of 0s)
    onsets = [2, 5, 8, 9]
    durations = [0, 0, 0, 0]
    descriptions = np.arange(1, len(onsets) + 1)
    raw.set_annotations(
        mne.Annotations(onset=onsets, duration=durations, description=descriptions)
    )

    assert utils.epochs_from_tasks(
        raw,
        [utils.Task("task1", onset_event_id=1, offset_event_id=utils.TASK_NEXT_EVENT)],
    )[0].tmax == pytest.approx(3)
    assert utils.epochs_from_tasks(
        raw, [utils.Task("task1", onset_event_id=1, offset_event_id=utils.TASK_END)]
    )[0].tmax == pytest.approx(8, abs=0.01)
    assert utils.epochs_from_tasks(
        raw,
        [
            utils.Task(
                "task1",
                onset_event_id=utils.TASK_BEGINNING,
                offset_event_id=utils.TASK_NEXT_EVENT,
            )
        ],
    )[0].tmax == pytest.approx(2, abs=0.01)
    assert utils.epochs_from_tasks(
        raw,
        [
            utils.Task(
                "task1",
                onset_event_id=utils.TASK_BEGINNING,
                offset_event_id=utils.TASK_END,
            )
        ],
    )[0].tmax == pytest.approx(10, abs=0.01)


def test_task_from_time_range():
    raw = get_fake_raw()
    tasks = [
        utils.Task("task1", onset_time=0, duration=1),  # task from start to 1 second
        utils.Task(
            "task2", onset_time=3, duration=2
        ),  # task from 3 seconds to 5 seconds
    ]

    all_epochs = utils.epochs_from_tasks(raw, tasks)
    assert len(all_epochs) == 2
    duration = all_epochs[1].times[-1] - all_epochs[1].times[0]
    assert duration == tasks[1].duration


def test_task_from_time_range_recurring():
    raw = get_fake_raw()
    tasks = [
        utils.Task("task1", onset_time=0, duration=1),  # task from start to 1 second
        utils.Task(
            "task1", onset_time=3, duration=2
        ),  # task from 3 seconds to 5 seconds
    ]

    all_epochs = utils.epochs_from_tasks(raw, tasks)
    assert len(all_epochs) == 1
    assert len(all_epochs[0]) == 2
    # Duration should be the shortest one
    duration = all_epochs[0].times[-1] - all_epochs[0].times[0]
    assert duration == tasks[0].duration

    # def test_task_onset_id_with_offset_duration():
    raw = get_fake_raw()
    # Define events using annotations (e.g., at 2s, 5s, and 8s with a duration of 0s)
    onsets = [2, 5, 8, 9]
    durations = [0, 0, 0, 0]
    descriptions = np.arange(1, len(onsets) + 1)
    raw.set_annotations(
        mne.Annotations(onset=onsets, duration=durations, description=descriptions)
    )

    tasks = [
        utils.Task("task1", onset_event_id=1, duration=2),
        utils.Task("rest", onset_event_id=2, duration=1),
    ]

    all_epochs = utils.epochs_from_tasks(raw, tasks)
    assert len(all_epochs) == len(tasks)
    assert all_epochs[0].tmax == pytest.approx(2)
    assert all_epochs[1].tmax == pytest.approx(1)


def test_mutually_exclusive_task_arguments():
    # no start
    with pytest.raises(Exception):
        utils.Task("task1")

    # both start
    with pytest.raises(Exception):
        utils.Task("task1", onset_event_id=1, onset_time=1, duration=1)

    # no end
    with pytest.raises(Exception):
        utils.Task("task1", onset_event_id=1)

    # both end
    with pytest.raises(Exception):
        utils.Task("task1", onset_time=1, offset_event_id=2, duration=2)

    # invalid combo
    with pytest.raises(Exception):
        utils.Task("task1", onset_time=1, offset_event_id=1)


def test_task_with_events_as_float_str():
    raw = get_fake_raw()
    onsets = [2, 5, 8, 9]
    durations = [0, 0, 0, 0]
    descriptions = [f"{x}.0" for x in np.arange(1, len(onsets) + 1)]
    annotations = mne.Annotations(
        onset=onsets, duration=durations, description=descriptions
    )
    raw.set_annotations(annotations)

    tasks = [
        utils.Task("task1", onset_event_id=1, offset_event_id=2),
        utils.Task("rest", onset_event_id=2, offset_event_id=3),
        utils.Task("task2", onset_event_id=3, offset_event_id=4),
    ]

    all_epochs = utils.epochs_from_tasks(raw, tasks)
    assert len(all_epochs) == len(tasks)
    assert all_epochs[0].tmax == pytest.approx(3)
    assert all_epochs[2].tmax == pytest.approx(1)


def test_task_enforce_id_as_int():
    raw = get_fake_raw()
    onsets = [2, 5, 8, 9]
    durations = [0, 0, 0, 0]
    descriptions = [f"{x}" for x in np.arange(1, len(onsets) + 1)]
    annotations = mne.Annotations(
        onset=onsets, duration=durations, description=descriptions
    )
    raw.set_annotations(annotations)

    with pytest.raises(ValueError):
        utils.epochs_from_tasks(
            raw, [utils.Task("task1", onset_event_id="1", offset_event_id=2)]
        )

    with pytest.raises(ValueError):
        utils.epochs_from_tasks(
            raw, [utils.Task("task1", onset_event_id=1, offset_event_id="2")]
        )


def test_downsampling():
    wavelet = ComplexMorletWavelet()
    signal = SyntheticSignal(n_points=2000).add_sin(1)
    res = wavelet.cwt(signal.y, signal.period)

    assert res.W.shape[0] == len(res.scales)
    assert res.W.shape[1] == len(signal.y)

    bins = 1000
    times, coif, W, factor = utils.downsample_in_time(
        res.times, res.coif, res.W, bins=bins
    )
    assert factor == len(signal.y) // bins
    assert len(times) == bins
    assert len(coif) == bins
    assert W.shape[0] == res.W.shape[0]  # no change
    assert W.shape[1] == bins


def test_downsampling_low_values():
    wavelet = ComplexMorletWavelet()
    signal = SyntheticSignal(duration=10, n_points=50).add_sin(1)
    res = wavelet.cwt(signal.y, signal.period)

    times, coif, W, factor = utils.downsample_in_time(res.times, res.coif, res.W)
    assert factor == 1
    assert len(times) == len(res.times)
    assert len(coif) == len(res.coif)
    assert W.shape[0] == res.W.shape[0]
    assert W.shape[1] == res.W.shape[1]


def test_downsampling_threshold():
    bins = 1000
    wavelet = ComplexMorletWavelet()
    signal = SyntheticSignal(duration=10, n_points=bins + 1).add_sin(1)
    res = wavelet.cwt(signal.y, signal.period)

    times, coif, W, factor = utils.downsample_in_time(
        res.times, res.coif, res.W, bins=bins
    )
    assert factor == 2
    expected_len = bins / 2 + 1
    assert len(times) == expected_len
    assert len(coif) == expected_len
    assert W.shape[1] == expected_len


def test_random_label():
    assert len(utils.generate_random_label(10)) == 10


def test_key_dict_as_data_frame():
    my_dict = {
        "foo": {
            "col1": "1",
            "col2": "2",
        },
        "bar": {
            "col1": "1",
            "col2": "2",
        },
    }
    df = utils.key_dict_as_data_frame(my_dict)

    assert df.columns[0] == "key"
    assert df.columns[1] == "col1"
    assert df.columns[2] == "col2"
    assert df["key"][0] == "foo"
    assert df["col1"][0] == "1"

    # Using column names
    df = utils.key_dict_as_data_frame(my_dict, col_names=["a", "b", "c"])
    assert df.columns[0] == "a"
    assert df.columns[1] == "b"
    assert df.columns[2] == "c"
    assert df["a"][0] == "foo"
    assert df["b"][0] == "1"


def test_normalizing_unknown_type():
    # per channel and frequency: baseline mean 2 and standard deviation 1,
    # task mean 5
    baseline = np.stack([np.full((2, 2), 1.0), np.full((2, 2), 3.0)])
    task = np.stack([np.full((2, 2), 4.0), np.full((2, 2), 6.0)])

    with pytest.raises(ValueError, match="zscore"):
        utils.normalizing(baseline, task, "zscore")

    # the two documented types still work
    np.testing.assert_allclose(
        utils.normalizing(baseline, task, "Zscore"), np.full((2, 2), 3.0)
    )
    np.testing.assert_allclose(
        utils.normalizing(baseline, task, "Logratio"), np.full((2, 2), np.log10(2.5))
    )


def _fake_epochs(n_channels, n_epochs=2, n_times=50, sfreq=100):
    info = mne.create_info(
        [f"Foo {i}" for i in range(n_channels)], sfreq=sfreq, ch_types="eeg"
    )
    data = np.random.randn(n_epochs, n_channels, n_times)
    return mne.EpochsArray(data, info)


def test_generate_virtual_epoch_odd_channel_count():
    epochs = _fake_epochs(n_channels=3)
    with pytest.raises(ValueError, match="even number of channels"):
        utils.generate_virtual_epoch(epochs, W=np.zeros((3, 3)))


def test_generate_virtual_epoch_even_channel_count():
    epochs = _fake_epochs(n_channels=4)
    simulated = utils.generate_virtual_epoch(epochs, W=np.zeros((4, 4)))
    assert simulated.get_data(copy=True).shape == epochs.get_data(copy=True).shape


def test_epochs_from_tasks_missing_onset_event():
    raw = get_fake_raw()
    raw.set_annotations(
        mne.Annotations(onset=[2, 5], duration=[0, 0], description=[1, 2])
    )
    tasks = [utils.Task("ghost", onset_event_id=7, offset_event_id=2)]

    with pytest.raises(ValueError, match='"ghost".*7'):
        utils.epochs_from_tasks(raw, tasks)


def _fake_raw_of_duration(duration, sfreq=100, n_channels=5):
    info = mne.create_info(
        [f"Foo {i}" for i in range(n_channels)], sfreq=sfreq, ch_types="eeg"
    )
    return mne.io.RawArray(np.random.randn(n_channels, int(sfreq * duration)), info)


def test_create_epochs_warns_on_different_epoch_counts():
    raw_long = _fake_raw_of_duration(10)
    raw_short = _fake_raw_of_duration(8)

    with pytest.warns(UserWarning, match="different numbers of epochs"):
        epo1, epo2 = utils.create_epochs([raw_long], [raw_short], duration=1.0)
    # a warning, not an error: both lists are still returned as before
    assert len(epo1[0]) != len(epo2[0])


def test_create_epochs_silent_on_equal_epoch_counts():
    import warnings

    raw1 = _fake_raw_of_duration(10)
    raw2 = _fake_raw_of_duration(10)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*different numbers of.*")
        epo1, epo2 = utils.create_epochs([raw1], [raw2], duration=1.0)
        # iterables without a length were accepted before and still are
        utils.create_epochs(iter([raw1]), iter([raw2]), duration=1.0)
    assert len(epo1[0]) == len(epo2[0])


def _ramp_raw(duration, sfreq=100):
    # each sample holds its own index, so an epoch's first value is its onset
    n_samples = int(sfreq * duration)
    info = mne.create_info(["ramp"], sfreq=sfreq, ch_types="eeg")
    return mne.io.RawArray(np.arange(n_samples, dtype=float)[np.newaxis, :], info)


@pytest.mark.parametrize("overlap", [0.0, 0.25, 0.5, 0.75])
def test_create_epochs_overlap_onsets(overlap):
    sfreq, duration = 100, 1.0
    raw1, raw2 = _ramp_raw(10, sfreq), _ramp_raw(10, sfreq)

    epo1, epo2 = utils.create_epochs([raw1], [raw2], duration=duration, overlap=overlap)

    step = int(round((duration - overlap) * sfreq))
    for epo in (epo1[0], epo2[0]):
        onsets = epo.get_data(copy=True)[:, 0, 0]
        np.testing.assert_array_equal(onsets, np.arange(len(onsets)) * step)
        # every epoch that fits in the 1000-sample recording is kept
        # (an epoch spans duration * sfreq + 1 samples because tmax is inclusive)
        assert len(onsets) == (1000 - (int(duration * sfreq) + 1)) // step + 1


def test_create_epochs_warns_on_different_recording_counts():
    raws = [_fake_raw_of_duration(10) for _ in range(3)]

    with pytest.warns(UserWarning, match="different numbers of recordings"):
        epo1, epo2 = utils.create_epochs(raws[:2], raws[2:], duration=1.0)
    # as before, only the recordings that have a counterpart are epoched
    assert len(epo1) == len(epo2) == 1
