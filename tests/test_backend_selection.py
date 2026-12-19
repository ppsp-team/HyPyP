"""Backend selection: ``optimization`` as a name, a list of names or 'auto'.

The selection itself is exercised on simulated machines: the availability
flags of ``hypyp.sync.base`` are patched, together with the result of the
device probe of ``hypyp.sync.kernels``, and nothing is computed on an
accelerated backend, so every test runs on any machine.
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
    # Bindings installed, but no device the kernels can use (#304).
    "mac_no_device": dict(
        TORCH=False, MPS=False, CUDA=False, NUMBA=True, METAL=True, CUPY=False
    ),
    "cuda_node_no_gpu": dict(
        TORCH=False, MPS=False, CUDA=False, NUMBA=True, METAL=False, CUPY=True
    ),
    "cuda_no_headers": dict(
        TORCH=False, MPS=False, CUDA=False, NUMBA=True, METAL=False, CUPY=True
    ),
    "cuda_no_headers_torch": dict(
        TORCH=True, MPS=False, CUDA=True, NUMBA=True, METAL=False, CUPY=True
    ),
}

#: What the device probe reports on the simulated machines where it fails;
#: on every other machine it reports a working device.
NO_HEADERS = (
    "CuPy sees a GPU but cannot compile and run a kernel (RuntimeError: "
    "Failed to find CUDA headers). If the message is about CUDA headers, set "
    "CUDA_PATH to the CUDA toolkit CuPy was built for"
)
DEVICE_PROBLEMS = {
    "mac_no_device": {"metal": "Metal finds no GPU device on this machine"},
    "cuda_node_no_gpu": {
        "cuda_kernel": "CuPy sees no usable GPU (CUDARuntimeError: "
        "cudaErrorInsufficientDriver)"
    },
    "cuda_no_headers": {"cuda_kernel": NO_HEADERS},
    "cuda_no_headers_torch": {"cuda_kernel": NO_HEADERS},
}

VALID_NAMES = ("numpy", "numba", "torch", "metal", "cuda_kernel")

#: Metrics whose GPU backend of choice is torch on both platforms; the other
#: three (PLI, wPLI, ACCorr) prefer the Metal and CUDA kernels.
EINSUM_METRICS = ("plv", "ccorr", "coh", "imcoh", "envcorr", "powcorr")


@pytest.fixture
def machine(monkeypatch):
    """Return a function that turns the process into a simulated machine."""

    def simulate(name: str) -> None:
        for short, value in MACHINES[name].items():
            monkeypatch.setattr(base, f"{short}_AVAILABLE", value)
        problems = DEVICE_PROBLEMS.get(name, {})
        monkeypatch.setattr(base, "_probe_device", problems.get)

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
# optimization='auto': truthful warnings; the GPU is found without torch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, backend, device",
    [("mac_no_torch", "metal", "mps"), ("cuda_no_torch", "cuda_kernel", "cuda")],
)
def test_auto_without_torch_selects_the_kernels(machine, name, backend, device):
    """#304: the platform is detected through the Metal and CUDA device
    probes too, so torch is not needed to reach the custom kernels."""
    machine(name)
    assert _select("pli", optimization="auto") == (backend, device, [])


def test_auto_without_torch_on_a_mac_explains_the_torch_metrics(machine):
    """On a Mac without torch, a metric whose only Mac GPU backend is torch
    falls back to the CPU, and the warning says that torch is missing."""
    machine("mac_no_torch")
    backend, _, messages = _select("plv", optimization="auto")
    assert backend == "numba"
    assert len(messages) == 1
    assert "platform 'mps'" in messages[0]
    assert "'torch': torch is not installed" in messages[0]


@pytest.mark.parametrize(
    "name, problem",
    [
        ("mac_no_device", "Metal finds no GPU device"),
        ("cuda_node_no_gpu", "CuPy sees no usable GPU"),
        ("cuda_no_headers", "CUDA_PATH"),
    ],
)
def test_auto_with_bindings_but_no_usable_device(machine, name, problem):
    """Bindings that import but cannot run: 'auto' stays on the CPU and the
    warning gives the reason the probe found, instead of a bare "No GPU"."""
    machine(name)
    backend, device, messages = _select("pli", optimization="auto")
    assert (backend, device) == ("numba", "cpu")
    assert len(messages) == 1
    assert "No usable GPU found" in messages[0]
    assert problem in messages[0]


@pytest.mark.parametrize("mode", ["pli", "wpli", "accorr"])
def test_auto_moves_past_cuda_kernels_that_cannot_compile(machine, mode):
    """With torch on CUDA and CUDA headers missing, 'auto' uses torch on the
    GPU instead of selecting kernels that fail at the first computation, and
    says why for the metrics whose first choice is the kernels (the default
    state of a cluster where CUDA_PATH is not set)."""
    machine("cuda_no_headers_torch")
    backend, device, messages = _select(mode, optimization="auto")
    assert (backend, device) == ("torch", "cuda")
    assert len(messages) == 1
    assert "cannot use the preferred backend" in messages[0]
    assert f"'cuda_kernel': {NO_HEADERS}" in messages[0]
    assert "CUDA_PATH" in messages[0]
    assert "Using 'torch' instead" in messages[0]


@pytest.mark.parametrize("mode", list(EINSUM_METRICS))
def test_auto_prefers_torch_on_cuda_for_the_einsum_metrics(machine, mode):
    """On CUDA, torch comes before the kernels for the six einsum metrics
    (benchmarks/results/narval-a100.md), so kernels that cannot compile are
    never reached and nothing is said; without torch the kernels are used,
    also in silence, as Metal is on a Mac without torch."""
    machine("cuda_no_headers_torch")
    assert _select(mode, optimization="auto") == ("torch", "cuda", [])
    machine("cuda")
    assert _select(mode, optimization="auto") == ("torch", "cuda", [])
    machine("cuda_no_torch")
    assert _select(mode, optimization="auto") == ("cuda_kernel", "cuda", [])


def test_auto_says_nothing_when_the_preferred_backend_runs(machine):
    """The new warning is about kernels that cannot run, not about torch
    being absent: a Mac without torch reaches Metal for PLI in silence."""
    machine("mac_no_torch")
    assert _select("pli", optimization="auto") == ("metal", "mps", [])
    machine("cuda_no_torch")
    assert _select("pli", optimization="auto") == ("cuda_kernel", "cuda", [])


def test_auto_never_selects_torch_on_the_cpu(machine, monkeypatch):
    """When the platform comes from a device probe and torch sees no GPU,
    torch is skipped: 'auto' would otherwise run torch on the CPU."""
    machine("mac_no_torch")
    monkeypatch.setattr(base, "TORCH_AVAILABLE", True)
    backend, _, messages = _select("plv", optimization="auto")
    assert backend == "numba"
    assert "torch does not see the mps GPU" in messages[0]


def test_auto_on_a_cpu_machine_keeps_its_warning(machine):
    machine("cpu")
    backend, _, messages = _select("plv", optimization="auto")
    assert backend == "numba"
    assert any("No GPU available" in m and "(numba)" in m for m in messages)


@pytest.mark.parametrize("mode", list(METRICS))
@pytest.mark.parametrize("name", list(MACHINES))
def test_default_auto_selection(machine, mode, name):
    """The AUTO_PRIORITY table and the fallbacks give the 0.6.2 selection,
    except without torch, where the kernels are now reached (#304), and on
    CUDA, where torch comes first for the six einsum metrics (measured in
    benchmarks/results/narval-a100.md)."""
    kernels_first = mode not in EINSUM_METRICS
    expected = {
        "mac": "metal" if kernels_first else "torch",
        "mac_no_torch": "metal" if kernels_first else "numba",
        "cuda": "cuda_kernel" if kernels_first else "torch",
        "cuda_no_torch": "cuda_kernel",
        "cpu": "numba",
        "cpu_torch": "numba",
        "mac_no_device": "numba",
        "cuda_node_no_gpu": "numba",
        "cuda_no_headers": "numba",
        "cuda_no_headers_torch": "torch",
    }[name]
    machine(name)
    assert _select(mode, optimization="auto")[0] == expected


@pytest.mark.parametrize(
    "name, backend",
    [
        ("mac_no_device", "metal"),
        ("cuda_node_no_gpu", "cuda_kernel"),
        ("cuda_no_headers", "cuda_kernel"),
    ],
)
def test_explicit_kernels_without_usable_device_fall_back(machine, name, backend):
    """An explicit request on a machine whose bindings import but cannot run
    warns with the reason and computes in numpy, as when the bindings are
    absent; it used to be accepted and to fail at the first computation."""
    machine(name)
    selected, device, messages = _select("pli", optimization=backend)
    assert (selected, device) == ("numpy", "cpu")
    assert len(messages) == 1
    assert f"optimization={backend!r} cannot run here" in messages[0]
    assert DEVICE_PROBLEMS[name][backend] in messages[0]


@pytest.mark.parametrize(
    "name, reason",
    [
        ("mac_no_device", "'metal': Metal finds no GPU device"),
        ("cuda_node_no_gpu", "'cuda_kernel': CuPy sees no usable GPU"),
    ],
)
def test_list_skips_kernels_without_usable_device(machine, name, reason):
    """A list moves past custom kernels that cannot run, and names why when
    nothing in it can."""
    machine(name)
    assert _select("pli", optimization=["metal", "cuda_kernel", "numba"])[0] == (
        "numba"
    )
    backend, _, messages = _select("pli", optimization=["metal", "cuda_kernel"])
    assert backend == "numpy"
    assert reason in messages[0]


def test_list_probes_only_the_backends_it_reaches(machine, monkeypatch):
    """A list that starts with a CPU backend runs no device probe."""
    machine("cpu")
    probed = []
    monkeypatch.setattr(base, "METAL_AVAILABLE", True)
    monkeypatch.setattr(base, "_probe_device", lambda b: probed.append(b))
    _select("pli", optimization=["numba", "metal"])
    assert probed == []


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
    assert seen["optimization"] == optimization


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
