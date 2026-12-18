"""Backend selection: ``optimization`` as a name, a list of names or 'auto'.

The selection itself is exercised on simulated machines: the availability
flags of ``hypyp.sync.base`` are patched, and nothing is computed on an
accelerated backend, so every test runs on any machine.

The test marked ``xfail(strict=True)`` describes a selection of
``optimization='auto'`` that is kept as it is (#304): it passes, and so fails
strictly, once that selection is changed on purpose.
"""

import warnings

import numpy as np
import pytest

import hypyp.sync.base as base
from hypyp import analyses
from hypyp.sync import METRICS, PLI, PLV, get_metric

#: Simulated machines: the flags of hypyp.sync.base that describe them.
MACHINES = {
    "mac": dict(TORCH=True, MPS=True, CUDA=False, NUMBA=True, METAL=True, CUPY=False),
    "mac_no_torch": dict(
        TORCH=False, MPS=False, CUDA=False, NUMBA=True, METAL=True, CUPY=False
    ),
    "cuda": dict(TORCH=True, MPS=False, CUDA=True, NUMBA=True, METAL=False, CUPY=True),
    "cuda_no_torch": dict(
        TORCH=False, MPS=False, CUDA=False, NUMBA=True, METAL=False, CUPY=True
    ),
    "cpu": dict(
        TORCH=False, MPS=False, CUDA=False, NUMBA=True, METAL=False, CUPY=False
    ),
    "cpu_torch": dict(
        TORCH=True, MPS=False, CUDA=False, NUMBA=True, METAL=False, CUPY=False
    ),
}

VALID_NAMES = ("numpy", "numba", "torch", "metal", "cuda_kernel")


@pytest.fixture
def machine(monkeypatch):
    """Return a function that turns the process into a simulated machine."""

    def simulate(name: str) -> None:
        for short, value in MACHINES[name].items():
            monkeypatch.setattr(base, f"{short}_AVAILABLE", value)

    return simulate


def _select(mode, **kwargs):
    """Construct the metric and return (backend, device, warning messages)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        metric = get_metric(mode, **kwargs)
    return metric._backend, metric._device, [str(w.message) for w in caught]


# ---------------------------------------------------------------------------
# Validation of optimization
# ---------------------------------------------------------------------------


def test_empty_list_raises(machine):
    machine("mac")
    with pytest.raises(ValueError, match="empty list"):
        get_metric("pli", optimization=[])


@pytest.mark.parametrize("names", [[None], ["metal", 3]])
def test_list_of_non_strings_raises(machine, names):
    machine("mac")
    with pytest.raises(TypeError, match="backend names as strings"):
        get_metric("pli", optimization=names)


@pytest.mark.parametrize("name", ["mac", "cpu"])
@pytest.mark.parametrize(
    "names", [["metl"], ["Metal"], ["metal", "metl"], ["auto"], ["metal", "auto"]]
)
def test_unknown_name_in_list_raises(machine, name, names):
    """A typo, a capital letter or 'auto' in a list is an error on every
    machine, including one without GPU."""
    machine(name)
    with pytest.raises(ValueError, match="Unknown backend name") as excinfo:
        get_metric("pli", optimization=names)
    for valid in VALID_NAMES:
        assert valid in str(excinfo.value)


@pytest.mark.parametrize("optimization", ["metl", "Metal", 5, {"metal"}])
def test_unknown_optimization_raises(machine, optimization):
    machine("mac")
    with pytest.raises(ValueError, match="Unknown optimization") as excinfo:
        get_metric("pli", optimization=optimization)
    assert "list" in str(excinfo.value)


def test_tuple_is_accepted_like_a_list(machine):
    machine("mac")
    assert (
        _select("pli", optimization=("numba", "metal"))[:2]
        == _select("pli", optimization=["numba", "metal"])[:2]
        == ("numba", "cpu")
    )


def test_check_backend_list_returns_a_list():
    assert PLI._check_backend_list(("metal", "torch")) == ["metal", "torch"]


def test_numpy_by_name_is_the_default(machine):
    machine("mac")
    assert (
        _select("plv", optimization="numpy") == _select("plv") == ("numpy", "cpu", [])
    )


@pytest.mark.parametrize("call", ["get_metric", "compute_sync", "pair_connectivity"])
def test_priority_argument_is_removed(call):
    """The priority argument of earlier versions no longer exists."""
    with pytest.raises(TypeError, match="priority"):
        if call == "get_metric":
            get_metric("plv", optimization="auto", priority=["torch"])
        elif call == "compute_sync":
            values = analyses.compute_freq_bands(_pair(), 256, {"alpha": [8, 12]})
            analyses.compute_sync(
                values, "plv", optimization="auto", priority=["torch"]
            )
        else:
            analyses.pair_connectivity(
                _pair(), 256, {"alpha": [8, 12]}, "plv", priority=["torch"]
            )


# ---------------------------------------------------------------------------
# Selection from a list
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, expected",
    [
        ("mac", ("metal", "mps")),
        ("mac_no_torch", ("metal", "mps")),
        ("cuda", ("cuda_kernel", "cuda")),
        ("cuda_no_torch", ("cuda_kernel", "cuda")),
        ("cpu", ("numba", "cpu")),
        ("cpu_torch", ("numba", "cpu")),
    ],
)
def test_one_list_serves_every_machine(machine, name, expected):
    """The first backend that can run is used, without a warning for the
    ones skipped before it. Without torch, a list still reaches the Metal and
    CUDA kernels, which 'auto' cannot detect (#304)."""
    machine(name)
    backend, device, messages = _select(
        "pli", optimization=["metal", "cuda_kernel", "numba"]
    )
    assert (backend, device) == expected
    assert messages == []


def test_cpu_backend_listed_first_is_selected(machine):
    """A CPU backend first in the list is used first (#305)."""
    machine("mac")
    assert _select("pli", optimization=["numba", "metal"])[:2] == ("numba", "cpu")


@pytest.mark.parametrize("name, device", [("mac", "mps"), ("cuda", "cuda")])
def test_torch_in_a_list_runs_on_its_gpu(machine, name, device):
    machine(name)
    assert _select("plv", optimization=["torch", "numba"])[:2] == ("torch", device)


def test_torch_without_gpu_is_skipped_in_a_list(machine):
    """A list names torch for its GPU: without one, the next backend is used."""
    machine("cpu_torch")
    assert _select("plv", optimization=["torch", "numba"])[:3] == ("numba", "cpu", [])


def test_list_moves_on_past_a_backend_the_metric_lacks(machine):
    """PLV has no Metal kernel: the next backend of the list is used."""
    machine("mac")
    assert PLV.supports("torch") and not PLV.supports("metal")
    assert _select("plv", optimization=["metal", "torch"])[:3] == ("torch", "mps", [])


@pytest.mark.parametrize(
    "name, names, reasons",
    [
        ("mac", ["cuda_kernel"], ["CuPy is not available"]),
        (
            "cpu",
            ["cuda_kernel", "torch"],
            ["CuPy is not available", "torch is not installed"],
        ),
        ("cpu_torch", ["torch"], ["torch sees no GPU"]),
        ("mac", ["metal"], ["'plv' has no Metal implementation"]),
    ],
)
def test_list_that_cannot_run_falls_back_to_numpy(machine, name, names, reasons):
    """When no backend of the list can run, numpy is used and the warning
    gives the reason for each backend."""
    machine(name)
    backend, device, messages = _select("plv", optimization=names)
    assert (backend, device) == ("numpy", "cpu")
    assert len(messages) == 1
    assert "Falling back to numpy" in messages[0]
    for reason in reasons:
        assert reason in messages[0]


def test_list_with_numpy_never_warns(machine):
    machine("cpu")
    assert _select("plv", optimization=["metal", "numpy"]) == ("numpy", "cpu", [])


# ---------------------------------------------------------------------------
# optimization='auto': truthful warnings, unchanged selection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, label", [("mac_no_torch", "Metal"), ("cuda_no_torch", "CUDA kernels")]
)
def test_auto_without_torch_names_the_installed_kernels(machine, name, label):
    """Without torch the platform cannot be detected; the warning used to say
    "No GPU available" although Metal or CuPy was there."""
    machine(name)
    backend, _, messages = _select("pli", optimization="auto")
    assert backend == "numba"
    assert any("torch is not installed" in m and label in m for m in messages)
    assert not any("No GPU available" in m for m in messages)


def test_auto_on_a_cpu_machine_keeps_its_warning(machine):
    machine("cpu")
    backend, _, messages = _select("plv", optimization="auto")
    assert backend == "numba"
    assert any("No GPU available" in m and "(numba)" in m for m in messages)


@pytest.mark.parametrize("mode", list(METRICS))
@pytest.mark.parametrize("name", list(MACHINES))
def test_default_auto_selection_unchanged(machine, mode, name):
    """The AUTO_PRIORITY table and the fallbacks give the 0.6.2 selection."""
    expected = {
        "mac": "metal" if mode in ("pli", "wpli", "accorr") else "torch",
        "mac_no_torch": "numba",
        "cuda": "cuda_kernel",
        "cuda_no_torch": "numba",
        "cpu": "numba",
        "cpu_torch": "numba",
    }[name]
    machine(name)
    assert _select(mode, optimization="auto")[0] == expected


@pytest.mark.xfail(
    strict=True, reason="#304: without torch, auto cannot select the Metal kernels"
)
def test_auto_without_torch_selects_metal(machine):
    machine("mac_no_torch")
    assert _select("pli", optimization="auto")[0] == "metal"


# ---------------------------------------------------------------------------
# pair_connectivity forwards optimization; errors are not masked
# ---------------------------------------------------------------------------


def _pair(n_epochs=2, n_channels=3, n_times=512, seed=0):
    rng = np.random.default_rng(seed)
    return np.stack(
        [rng.standard_normal((n_epochs, n_channels, n_times)) for _ in range(2)]
    )


@pytest.mark.parametrize("optimization", ["auto", ["torch", "numba"]])
def test_pair_connectivity_forwards_optimization(monkeypatch, optimization):
    seen = {}
    real = analyses.compute_sync

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(analyses, "compute_sync", spy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        analyses.pair_connectivity(
            _pair(), 256, {"alpha": [8, 12]}, "plv", optimization=optimization
        )
    assert seen == {"optimization": optimization}


def test_pair_connectivity_default_unchanged():
    data = _pair()
    values = analyses.compute_freq_bands(data, 256, {"alpha": [8, 12]})
    expected = analyses.compute_sync(values, "plv", True)
    con = analyses.pair_connectivity(data, 256, {"alpha": [8, 12]}, "plv")
    np.testing.assert_array_equal(con, expected)


def test_error_inside_compute_is_not_masked(monkeypatch):
    """A ValueError raised while computing keeps its own message."""

    def broken(self, complex_signal, n_samp, transpose_axes):
        raise ValueError("raised inside compute")

    monkeypatch.setattr(PLV, "_compute_numpy", broken)
    values = analyses.compute_freq_bands(_pair(), 256, {"alpha": [8, 12]})
    with pytest.raises(ValueError, match="raised inside compute"):
        analyses.compute_sync(values, "plv")
    with pytest.raises(ValueError, match="raised inside compute"):
        analyses.pair_connectivity(_pair(), 256, {"alpha": [8, 12]}, "plv")
