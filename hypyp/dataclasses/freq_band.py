from dataclasses import dataclass


@dataclass
class FreqBand:
    name: str
    fmin: float
    fmax: float

    def __getitem__(self, key) -> float:
        if key == 0:
            return self.fmin
        if key == 1:
            return self.fmax
        # IndexError (not ValueError) so that `fmin, fmax = band` works
        raise IndexError(f"key must be 0 or 1. Received {key}")

    def __iter__(self):
        return iter((self.fmin, self.fmax))


@dataclass
class FreqBands:
    bands: list[FreqBand]

    def __init__(self, freq_bands_dict: dict):
        self.bands = []
        for k, v in freq_bands_dict.items():
            self.bands.append(FreqBand(k, v[0], v[1]))

    @staticmethod
    def from_simple_min_max(fmin: float, fmax: float) -> "FreqBands":
        name = f"{fmin}-{fmax}"
        return FreqBands({name: (fmin, fmax)})

    @property
    def as_dict(self):
        out = {}
        for band in self.bands:
            out[band.name] = [band.fmin, band.fmax]
        return out

    def __getitem__(self, key) -> FreqBand:
        if isinstance(key, str):
            for band in self.bands:
                if band.name == key:
                    return band
            raise IndexError(f"Cannot find frequency band with key '{key}'")
        return self.bands[key]

    def __len__(self) -> int:
        return len(self.bands)

    def __iter__(self):
        return iter(self.bands)


# Typical frequency bands
FREQ_BANDS_ALPHA_LOW_HIGH = FreqBands(
    {"Alpha-Low": [7.5, 11], "Alpha-High": [11.5, 13]}
)
