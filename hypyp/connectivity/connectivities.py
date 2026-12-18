from collections import OrderedDict

import numpy as np
import pandas as pd

from ..dataclasses.freq_band import FreqBands
from .connectivity import Connectivity
from ..plots import plot_coherence_matrix


class Connectivities:
    mode: str
    inter: list[Connectivity]
    intras: list[list[Connectivity]]
    is_averaged: bool

    @staticmethod
    def matrix_is_averaged(matrix: np.ndarray):
        """
        Expected shape when averaged:     (n_bands, 2*n_ch, 2*n_ch)
        Expected shape when not averaged: (n_bands, n_epochs, 2*n_ch, 2*n_ch)
        """
        if len(matrix.shape) == 3:
            return True
        elif len(matrix.shape) == 4:
            return False
        else:
            raise ValueError(
                f"Received matrix have an invalid shape: {np.shape(matrix)}"
            )

    def __init__(
        self,
        mode: str,
        freq_bands: FreqBands,
        matrix: np.ndarray,
        ch_names: list[str] | tuple[list[str], list[str]],
    ):
        self.mode = mode
        self.inter = []
        self.intras = [[], []]
        self.is_averaged = Connectivities.matrix_is_averaged(matrix)

        # Determine the number of channels
        n_ch = matrix.shape[-1] // 2

        if self.is_averaged:
            # add a "epoch" dimension to simplify code below, even of there is a single value when averaged
            matrix = np.expand_dims(matrix, axis=1)

        if not isinstance(ch_names, tuple):
            ch_names = (ch_names, ch_names)

        for i, freq_band in enumerate(freq_bands):
            range_axis_1 = slice(0, n_ch)
            range_axis_2 = slice(n_ch, 2 * n_ch)
            values = matrix[i, :, range_axis_1, range_axis_2]
            C = (values - np.mean(values[:])) / np.std(values[:])

            # drop the epoch dimension when averaged
            if self.is_averaged:
                values = np.squeeze(values, axis=0)

            self.inter.append(Connectivity(freq_band, values, C, ch_names))

        for subject_idx in [0, 1]:
            for i, freq_band in enumerate(freq_bands):
                range_axis_1 = slice((subject_idx * n_ch), ((subject_idx + 1) * n_ch))
                range_axis_2 = range_axis_1

                # copy: zeroing the diagonal below must not modify the caller's matrix
                values = matrix[i, :, range_axis_1, range_axis_2].copy()
                for epoch_idx in range(values.shape[0]):
                    values[epoch_idx] -= np.diag(np.diag(values[epoch_idx]))
                C = (values - np.mean(values[:])) / np.std(values[:])

                # drop the epoch dimension when averaged
                if self.is_averaged:
                    values = np.squeeze(values, axis=0)

                ch_names_pair = (ch_names[subject_idx], ch_names[subject_idx])
                self.intras[subject_idx].append(
                    Connectivity(freq_band, values, C, ch_names_pair)
                )

    @property
    def intra1(self) -> list[Connectivity]:
        return self.intras[0]

    @property
    def intra2(self) -> list[Connectivity]:
        return self.intras[1]

    def get_based_on_subject_id(self, subject_id: int = None):
        if subject_id == 0:
            raise ValueError("This method expects subject_id starting at 1, not 0")

        if subject_id is None:
            return self.inter

        if subject_id == 1:
            return self.intra1

        if subject_id == 2:
            return self.intra2

        raise ValueError(f"Cannot have connectivity of subject_id '{subject_id}'")

    def get_for_freq_band(self, freq_band_name, subject_id: int | None):
        for connectivity in self.get_based_on_subject_id(subject_id):
            if connectivity.freq_band.name == freq_band_name:
                return connectivity

        raise ValueError(f"Cannot find connectivity for freq_band {freq_band_name}")

    def get_inter_for_freq_band(self, freq_band_name):
        return self.get_for_freq_band(freq_band_name, None)

    def get_intra_for_freq_band(self, freq_band_name, subject_id: int):
        return self.get_for_freq_band(freq_band_name, subject_id)

    def plot_connectivity_for_freq_band(self, freq_band_name):
        conn = self.get_inter_for_freq_band(freq_band_name)
        flat = conn.zscore.flatten()
        dfs = []
        df_inter = pd.DataFrame(
            {
                "coherence": flat,
                "channel1": np.repeat(conn.ch_names[0], len(conn.ch_names[1])),
                "channel2": np.array(conn.ch_names[1] * len(conn.ch_names[0])),
                "is_intra": np.full_like(flat, False),
                "is_intra_of": np.full_like(flat, None),
            }
        )
        dfs.append(df_inter)

        for subject_id in [1, 2]:
            conn = self.get_intra_for_freq_band(freq_band_name, subject_id)
            flat = conn.zscore.flatten()
            df_intra = pd.DataFrame(
                {
                    "coherence": flat,
                    "channel1": np.repeat(conn.ch_names[0], len(conn.ch_names[0])),
                    "channel2": np.array(conn.ch_names[0] * len(conn.ch_names[0])),
                    "is_intra": np.full_like(flat, True),
                    "is_intra_of": np.full_like(flat, subject_id),
                }
            )
            dfs.append(df_intra)

        df = pd.concat(dfs, ignore_index=True)

        return plot_coherence_matrix(
            df, "subject1", "subject2", "channel1", "channel2", []
        )
