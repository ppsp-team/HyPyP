from typing import List
import os
from pathlib import Path
from zipfile import ZipFile

from hypyp.datasets import fnirs_samples

# MNE-style cache directory — respects MNE_DATA env var, mirrors hypyp.datasets convention
_CACHE_DIR = os.path.join(
    os.environ.get("MNE_DATA", os.path.expanduser("~/mne_data")),
    "HypypData",
    "fnirs",
    "downloads",
)


class DataBrowser:
    paths: List[str]

    def __init__(self):
        """
        The DataBrowser class allows to recursively list NIRS files in folders and detect file type

        It can also download demo dataset for convenience.
        """
        self.paths = []

    def add_source(self, path: str):
        """
        Add a folder to look for NIRS files

        Args:
            path (str): absolute path to add

        Returns:
            self: the DataBrowser object itself. Useful for chaining operations
        """
        self.paths.append(path)
        return self

    @staticmethod
    def is_path_nirx(path: str) -> bool:
        return os.path.isfile(path) and path.endswith(".hdr")

    @staticmethod
    def is_path_fif(path: str) -> bool:
        return os.path.isfile(path) and path.endswith(".fif")

    @staticmethod
    def is_path_snirf(path: str) -> bool:
        return os.path.isfile(path) and path.endswith(".snirf")

    def list_all_files(self) -> List[str]:
        """
        Recursively list all the NIRS files found in the source paths

        Returns:
            List[str]: list of absolute file paths
        """
        file_paths = []
        for root_path in self.paths:
            if not Path(root_path).exists():
                continue
            for path in Path(root_path).rglob("*"):
                if DataBrowser.is_path_fif(str(path)):
                    file_paths.append(str(path.absolute()))

                elif DataBrowser.is_path_nirx(str(path)):
                    file_paths.append(str(path.absolute()))

                elif DataBrowser.is_path_snirf(str(path)):
                    file_paths.append(str(path.absolute()))

        # remove duplicates
        unique = list(set(file_paths))
        unique.sort()
        return unique

    def download_demo_fnirs_dataset(self) -> str:
        """
        Download sample data
        """

        for f in fnirs_samples():
            self.add_source(os.path.dirname(f))

    def download_demo_dataset(self) -> str:
        raise RuntimeError("This has been removed. Use datasets.py instead to get data")
