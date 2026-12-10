from typing import List, Tuple
import warnings

from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

from .pair_signals import PairSignals
from .coherence_data_frame import CoherenceDataFrame
from ..plots import plot_wavelet_transform_weights
from ..utils import downsample_in_time
from .cwt import CWT

MASK_THRESHOLD = 0.5
DEFAULT_TS_WINDOW_SIZE_SECONDS = 5


class WTC:
    W: np.ndarray
    cwts: Tuple[CWT]

    times: np.ndarray
    scales: np.ndarray
    periods: np.ndarray
    frequencies: np.ndarray

    coi: np.ndarray
    coif: np.ndarray

    is_intra: bool
    is_intra_of: int
    is_pseudo: bool

    task: str
    epoch_id: int
    section_id: int

    label_dyad: str
    label_pair: str
    label_s1: str
    label_s2: str
    label_ch1: str
    label_ch2: str
    label_roi1: str
    label_roi2: str

    dt: float
    sfreq: float
    nyquist: float

    wtc_masked: np.ma.MaskedArray
    coherence_metric: float
    coherence_masked: float

    bin_seconds: float | None
    period_cuts: List[float] | None
    coherence_bins: List[Tuple[float, float, str, str]]

    wavelet_library: str
    wavelet_name_with_args: str

    def __init__(
        self,
        W: np.ndarray,
        times: np.ndarray,
        scales: np.ndarray,
        periods: np.ndarray,
        coi: np.ndarray,
        pair: PairSignals,
        bin_seconds: float | None = None,
        period_cuts: List[float] | None = None,
        frequency_cuts: List[float] | None = None,
        wavelet_library: str = "",
        wavelet_name_with_args: str = "",
        cwts: Tuple[CWT, CWT] = None,
    ):
        """
        The WTC object holds the results of a Wavelet Transform Coherence

        Args:
            wtc (np.ndarray): weights of the coherence
            times (np.ndarray): timecodes
            scales (np.ndarray): scales used
            periods (np.ndarray): scales in "seconds"
            coi (np.ndarray): cone of influence
            pair (PairSignals): pair of signals used
            bin_seconds (float | None, optional): split in bins every X seconds. Defaults to None.
            period_cuts (List[float] | None, optional): split in bins in frequency domain at the specified periods. Use this OR frequency_cuts Defaults to None.
            frequency_cuts (List[float] | None, optional): split in bins in frequency domain at the specified frequencies. Use this OR period_cuts. Defaults to None.
            wavelet_library (str, optional): name of the library/implementation used. Defaults to ''.
            wavelet_name (str, optional): name of the wavelet (includes wavelet parameters). Defaults to ''.
        """
        self.W = W
        self.cwts = cwts

        self.times = times
        self.scales = scales
        self.periods = periods
        self.frequencies = 1 / periods

        self.coi = coi
        self.coif = 1 / coi

        self.is_intra = pair.is_intra
        self.is_intra_of = pair.is_intra_of
        self.is_pseudo = pair.is_pseudo

        self.task = pair.label_task
        self.epoch_id = pair.epoch_idx
        self.section_id = pair.section_idx

        self.label_dyad = pair.label_dyad
        self.label_pair = pair.label
        self.label_s1 = pair.label_s1
        self.label_s2 = pair.label_s2
        self.label_ch1 = pair.label_ch1
        self.label_ch2 = pair.label_ch2
        self.label_roi1 = pair.label_roi1
        self.label_roi2 = pair.label_roi2

        # IMPORTANT: These will not change when we downsample
        dt = times[1] - times[0]
        self.dt = dt
        self.sfreq = 1 / dt
        self.nyquist = self.sfreq / 2

        self.bin_seconds = bin_seconds

        if period_cuts is not None and frequency_cuts is not None:
            raise RuntimeError("Cannot specify both period_cuts and frequency_cuts")

        if frequency_cuts is not None:
            self.period_cuts = list(1 / np.array(frequency_cuts))
        elif period_cuts is not None:
            self.period_cuts = period_cuts
        else:
            self.period_cuts = None

        self.coherence_bins = []

        self.wavelet_library = wavelet_library
        self.wavelet_name_with_args = wavelet_name_with_args

        self._compute_coherence_in_coi()

    @property
    def frequency_cuts(self):
        if self.period_cuts is None:
            return None
        return 1 / np.array(self.period_cuts)

    @property
    def cwt1(self):
        if self.cwts is None:
            return None
        return self.cwts[0]

    @property
    def cwt2(self):
        if self.cwts is None:
            return None
        return self.cwts[1]

    @property
    def ranges_indices(self):
        n_periods = len(self.periods)
        if self.period_cuts is None:
            # single bin
            ranges_indices = [(0, n_periods)]
        else:
            ranges_indices = []
            low_idx = 0
            for period_cut in self.period_cuts:
                cursor_idx = low_idx

                if cursor_idx < n_periods and period_cut < self.periods[cursor_idx]:
                    # period cut is too small, skip
                    continue  # for loop, next period_cut

                while cursor_idx < n_periods:
                    cursor_period = self.periods[cursor_idx]
                    if cursor_period > period_cut and cursor_idx > low_idx:
                        high_idx = cursor_idx
                        ranges_indices.append((low_idx, high_idx))
                        # next "low" is the last "high"
                        low_idx = high_idx
                        break
                    cursor_idx += 1

            # add one last for the remaining
            if len(ranges_indices) == 0:
                ranges_indices.append((0, n_periods))
            else:
                last_range_value = ranges_indices[-1][1]
                if last_range_value < n_periods:
                    ranges_indices.append((last_range_value, n_periods))

        return ranges_indices

    @property
    def p_ranges(self):
        """Deprecated: use ranges_indices"""
        warnings.warn(
            "WTC.p_ranges is deprecated, use WTC.ranges_indices",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.ranges_indices

    @property
    def p_ranges_str(self):
        """Deprecated: use freq_ranges_str"""
        warnings.warn(
            "WTC.p_ranges_str is deprecated, use WTC.freq_ranges_str",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.freq_ranges_str

    @property
    def freq_ranges_str(self):
        ret = []
        for p_start, p_end in self.ranges_indices:
            ret.append(
                f"{self.frequencies[p_start]:.2f}Hz-{self.frequencies[p_end - 1]:.2f}Hz"
            )
        return ret

    @property
    def t_ranges(self):
        # don't use self.dt because we want to deal with downsampled data as well
        dt = self.times[1] - self.times[0]

        if self.bin_seconds is None:
            # single bin
            t_ranges = [(0, len(self.times))]
        else:
            t_ranges = []
            duration = len(self.times) * dt
            t_steps = int(duration / self.bin_seconds)
            t_size = int(self.bin_seconds / dt)
            for t_step in range(t_steps):
                t_start = t_step * t_size
                t_stop = t_start + t_size
                t_ranges.append((t_start, t_stop))
        return t_ranges

    def _compute_coherence_in_coi(self):
        # don't use self.dt because we want to deal with downsampled data as well
        dt = self.times[1] - self.times[0]

        mask = self.periods[:, np.newaxis] > self.coi
        self.wtc_masked = np.ma.masked_array(self.W, mask)

        coherence = np.mean(self.wtc_masked)
        coherence_masked = np.mean(self.wtc_masked.mask)
        if np.ma.is_masked(coherence) or not np.isfinite(coherence):
            coherence = np.nan

        self.coherence_metric = coherence
        self.coherence_masked = coherence_masked

        # Time and period bins split
        self.coherence_bins = []

        # loop over time bins and period bins
        for t_start, t_stop in self.t_ranges:
            for p_start, p_stop in self.ranges_indices:
                wtc_bin = self.wtc_masked[p_start:p_stop, t_start:t_stop]
                coherence_bin = np.mean(wtc_bin)
                coherence_masked = np.mean(wtc_bin.mask)
                if (
                    np.ma.is_masked(coherence_bin)
                    or not np.isfinite(coherence_bin)
                    or coherence_masked > MASK_THRESHOLD
                ):
                    coherence_bin = np.nan
                self.coherence_bins.append(
                    (
                        coherence_bin,
                        coherence_masked,
                        f"{np.round(t_start * dt):.0f}-{np.round(t_stop * dt):.0f}",
                        f"{self.periods[p_start]:.1f}-{self.periods[p_stop - 1]:.1f}",
                    )
                )

    def downsample_in_time(self, bins: int):
        """
        Merge weights together over time to save memory and allow for faster displaying

        Args:
            bins (int): number of bins to keep
        """
        self.times, self.W, self.coi, self.coif, _factor = downsample_in_time(
            self.times, self.W, self.coi, self.coif, bins=bins
        )
        # must recompute coherence in cone of interest
        self._compute_coherence_in_coi()

    def _moving_average_1d(self, arr, window_size):
        """
        Centered moving average that skips undefined (NaN) values.

        Each output value is the mean of the defined input values in its window.
        Near the ends of the array the window is truncated instead of padded with zeros,
        so the edges are not pulled towards 0. A value that is undefined in the input
        stays undefined in the output, and does not spread to its neighbours.
        """
        arr = np.asarray(arr, dtype=float)
        is_defined = ~np.isnan(arr)
        kernel = np.ones(window_size)
        sums = np.convolve(np.where(is_defined, arr, 0.0), kernel, mode="same")
        counts = np.convolve(is_defined.astype(float), kernel, mode="same")
        with np.errstate(invalid="ignore", divide="ignore"):
            result = sums / counts
        result[~is_defined] = np.nan
        return result

    def get_as_time_series(
        self,
        window_size_seconds: float = None,
        disable_moving_window: bool = False,
    ) -> np.ndarray:
        n_ts = self.wtc_masked.shape[1]
        n_ranges = len(self.ranges_indices)
        mat = np.zeros((n_ranges, n_ts))

        if window_size_seconds is None:
            window_size_seconds = DEFAULT_TS_WINDOW_SIZE_SECONDS

        # for each range, squash all coherence values to get a time series for each range
        for range_idx, range_indices in enumerate(self.ranges_indices):
            range_start, range_end = range_indices
            wtc_range_masked = self.wtc_masked[range_start:range_end]

            # transform to np.nan, we don't want to keep masked values as they no longer make sense
            wtc_range = wtc_range_masked.filled(np.nan)

            # squash the values in range in individual time series
            mat[range_idx, :] = np.nanmean(wtc_range, axis=0)

        if disable_moving_window:
            return mat

        # make sure our window is at least 1 and not bigger than the data itself
        # use the spacing of self.times, not self.dt: they differ after downsample_in_time()
        times_dt = self.times[1] - self.times[0]
        window_size = min(n_ts, max(1, int(window_size_seconds / times_dt)))

        return np.apply_along_axis(self._moving_average_1d, 1, mat, window_size)

    @property
    def as_frame_rows(self) -> List[List]:
        # IMPORTANT: must match the ordering of COHERENCE_FRAME_COLUMNS
        frames = []
        for bin_id in range(len(self.coherence_bins)):
            frames.append(
                [
                    self.label_dyad,
                    self.is_intra,
                    self.is_intra_of,
                    self.is_pseudo,
                    self.label_s1,
                    self.label_s2,
                    self.label_roi1,
                    self.label_roi2,
                    self.label_ch1,
                    self.label_ch2,
                    self.task,
                    self.epoch_id,
                    self.section_id,
                    bin_id,
                    self.coherence_bins[bin_id][0],  # metric
                    self.coherence_bins[bin_id][1],  # masked
                    self.coherence_bins[bin_id][2],  # time range
                    self.coherence_bins[bin_id][3],  # period range
                    self.wavelet_library,
                    self.wavelet_name_with_args,
                ]
            )
        return frames

    def to_frame(self) -> CoherenceDataFrame:
        """
        Get a typed pandas DataFrame from the WTC

        Returns:
            CoherenceDataFrame: typed pandas dataframe of the computed coherence
        """
        df = CoherenceDataFrame.from_wtc_frame_rows(self.as_frame_rows)
        return df

    #
    # Plots
    #
    def plot(self, **kwargs) -> Figure:
        """
        Plot the weights of the WTC

        Returns:
            Figure: matplotlib.Figure
        """
        if "title" not in kwargs:
            kwargs["title"] = (
                f"{self.label_s1}[{self.label_ch1}] - {self.label_s2}[{self.label_ch2}]"
            )

        return plot_wavelet_transform_weights(
            self.W,
            self.times,
            self.frequencies,
            self.coif,
            self.sfreq,
            bin_seconds=self.bin_seconds,
            frequency_cuts=self.frequency_cuts,
            **kwargs,
        )
