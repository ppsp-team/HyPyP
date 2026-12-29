"""Geometric and numerical checks on the artists drawn by hypyp.viz (#338).

The expected positions come from the sensor markers and head outlines that are
drawn on the figure, not from the link plotting code under test.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mne
import numpy as np
import pytest
from matplotlib.patches import Circle

from hypyp import viz

# spread evenly over the scalp, so their centroid is close to the head centre
WHOLE_HEAD = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8",
    "P7", "P3", "Pz", "P4", "P8", "O1", "O2",
]  # fmt: skip
FEW = ["Fp1", "C3", "Pz", "O2", "F4", "T7"]

PLOTS = [("2d", "inter"), ("2d", "intra"), ("3d", "inter"), ("3d", "intra")]


@pytest.fixture(autouse=True)
def close_figures(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)
    yield
    plt.close("all")


def make_epochs(names):
    info = mne.create_info(list(names), sfreq=256, ch_types="eeg")
    epochs = mne.EpochsArray(np.zeros((2, len(names), 16)), info, verbose=False)
    return epochs.set_montage("standard_1020")


def new_axes(dim):
    fig = plt.figure()
    return fig.add_subplot(projection="3d") if dim == "3d" else fig.add_subplot()


def line_points(line, dim):
    """Points of a drawn line, shape (n_points, 2 or 3)."""
    data = line.get_data_3d() if dim == "3d" else line.get_data()
    return np.array(data, dtype=float).T


def sensor_positions(dim, kind, epo1, epo2, **kwargs):
    """Where the sensors are drawn: participant 1 first, then participant 2."""
    ax = new_axes(dim)
    plot = getattr(viz, f"plot_sensors_{dim}_{kind}")
    if dim == "2d":
        plot(epo1, epo2, lab=False, **kwargs)
        return np.concatenate([line_points(line, dim) for line in ax.get_lines()])
    plot(ax, epo1, epo2, lab=False, **kwargs)
    return np.array([np.ravel(c._offsets3d) for c in ax.collections], dtype=float)


def draw_links(dim, kind, epo1, epo2, matrices, **kwargs):
    ax = new_axes(dim)
    plot = getattr(viz, f"plot_links_{dim}_{kind}")
    head = (ax, epo1, epo2) if dim == "3d" else (epo1, epo2)
    plot(*head, *matrices, steps=2, **kwargs)  # steps=2: one straight line per link
    return ax


def links(dim, kind, epo1, epo2, matrices, **kwargs):
    """Drawn links as (start sensor, end sensor, line)."""
    sensors = sensor_positions(dim, kind, epo1, epo2)
    found = []
    for line in draw_links(dim, kind, epo1, epo2, matrices, **kwargs).get_lines():
        ends = line_points(line, dim)
        i, j = (int(np.argmin(np.linalg.norm(sensors - end, axis=1))) for end in ends)
        np.testing.assert_allclose(sensors[[i, j]], ends, atol=1e-12)
        found.append((i, j, line))
    return found


# --- matrix shapes -------------------------------------------------------------


@pytest.mark.parametrize("dim", ["2d", "3d"])
@pytest.mark.parametrize("shape", [(7, 7), (3, 4), (4, 3, 1)])
def test_inter_rejects_matrix_of_wrong_shape(dim, shape):
    epo1, epo2 = make_epochs(FEW[:4]), make_epochs(FEW[:3])
    with pytest.raises(ValueError, match=r"C must have shape \(4, 3\)"):
        draw_links(dim, "inter", epo1, epo2, [np.ones(shape)], threshold=0.5)
    assert not plt.gca().get_lines()


@pytest.mark.parametrize("dim", ["2d", "3d"])
@pytest.mark.parametrize(
    "shape1, shape2, message",
    [
        ((7, 7), (3, 3), r"C1 must have shape \(4, 4\).*got \(7, 7\)"),
        ((4, 4), (4, 4), r"C2 must have shape \(3, 3\).*got \(4, 4\)"),
    ],
)
def test_intra_rejects_matrix_of_wrong_shape(dim, shape1, shape2, message):
    epo1, epo2 = make_epochs(FEW[:4]), make_epochs(FEW[:3])
    matrices = [np.ones(shape1), np.ones(shape2)]
    with pytest.raises(ValueError, match=message):
        draw_links(dim, "intra", epo1, epo2, matrices, threshold=0.5)
    assert not plt.gca().get_lines()


# --- diagonal ------------------------------------------------------------------


@pytest.mark.parametrize("dim", ["2d", "3d"])
def test_intra_draws_no_self_links(dim):
    epo1, epo2 = make_epochs(FEW[:4]), make_epochs(FEW[:3])
    matrices = [np.ones((4, 4)), np.ones((3, 3))]
    drawn = links(dim, "intra", epo1, epo2, matrices, threshold=0.5)
    expected = {(i, j) for i in range(4) for j in range(4) if i != j}
    expected |= {(4 + i, 4 + j) for i in range(3) for j in range(3) if i != j}
    assert sorted((i, j) for i, j, _ in drawn) == sorted(expected)


@pytest.mark.parametrize("dim", ["2d", "3d"])
@pytest.mark.parametrize("n1, n2", [(6, 6), (6, 5)])
def test_intra_auto_threshold_ignores_diagonal(dim, n1, n2):
    epo1, epo2 = make_epochs(FEW[:n1]), make_epochs(FEW[:n2])
    matrices = [np.eye(n1), np.eye(n2)]
    for C in matrices:
        C[0, 1] = C[1, 0] = 0.1  # weak next to the diagonal of 1.0
    drawn = links(dim, "intra", epo1, epo2, matrices)  # threshold='auto'
    assert sorted((i, j) for i, j, _ in drawn) == [
        (0, 1),
        (1, 0),
        (n1, n1 + 1),
        (n1 + 1, n1),
    ]
    # the strongest link drawn gets the full width, whatever the diagonal is
    np.testing.assert_allclose([line.get_linewidth() for *_, line in drawn], 1.8)


# --- line widths ---------------------------------------------------------------

# (row, column) -> value: the most negative one is stronger than any positive one
MIXED = {(0, 1): 0.3, (0, 2): -0.9, (1, 0): 0.5, (1, 2): -0.5, (2, 0): -0.3}
# no value reaches the threshold on the positive side
NEGATIVE = {key: -abs(value) for key, value in MIXED.items()}
# every link sits exactly on the threshold, which is also the largest magnitude
AT_THRESHOLD = {(0, 1): 0.2, (0, 2): -0.2}


def signed_links(dim, kind, values):
    """Draw ``values`` (plus one NaN) with threshold 0.2, keyed like ``values``."""
    epo1, epo2 = make_epochs(FEW[:4]), make_epochs(FEW[:3])
    C = np.zeros((4, 3) if kind == "inter" else (4, 4))
    for key, value in values.items():
        C[key] = value
    C[3, 0] = np.nan
    matrices = [C] if kind == "inter" else [C, np.zeros((3, 3))]
    drawn = links(dim, kind, epo1, epo2, matrices, threshold=0.2)
    offset = 4 if kind == "inter" else 0
    lines = {(i, j - offset): line for i, j, line in drawn}
    assert set(lines) == set(values)
    return lines


@pytest.mark.parametrize("dim, kind", PLOTS)
@pytest.mark.parametrize("values", [MIXED, NEGATIVE], ids=["mixed", "negative"])
def test_width_grows_with_magnitude_and_colour_keeps_sign(dim, kind, values):
    lines = signed_links(dim, kind, values)
    width = {key: line.get_linewidth() for key, line in lines.items()}
    for a in values:
        for b in values:
            if abs(values[a]) == abs(values[b]):
                assert width[a] == pytest.approx(width[b])
            elif abs(values[a]) < abs(values[b]):
                assert width[a] < width[b]
    assert all(0.2 <= w <= 1.8 + 1e-12 for w in width.values())
    assert width[(0, 2)] == pytest.approx(1.8)
    for key, line in lines.items():
        red, _, blue, alpha = matplotlib.colors.to_rgba(line.get_color())
        assert alpha == 1
        assert red > blue if values[key] > 0 else blue > red


@pytest.mark.parametrize("dim, kind", PLOTS)
def test_width_is_finite_when_every_link_is_at_the_threshold(dim, kind):
    lines = signed_links(dim, kind, AT_THRESHOLD)
    np.testing.assert_allclose([line.get_linewidth() for line in lines.values()], 0.2)


# --- child heads ---------------------------------------------------------------

# (children, child_head, index of the child participant or None)
CHILD_CASES = [(False, False, None), (True, False, 0), (True, True, 1)]


def extent(points):
    """Largest distance of the points from their centroid, in the horizontal plane."""
    xy = points[:, :2]
    return np.linalg.norm(xy - xy.mean(axis=0), axis=1).max()


def check_heads(centres, radii, sensors, child):
    """Each head holds its own sensors, and only the child's head and cap shrink."""
    for centre, radius, points in zip(centres, radii, sensors):
        offset = np.linalg.norm(points[:, :2].mean(axis=0) - centre)
        assert offset < 0.4 * radius
    if child is None:
        assert radii[0] == pytest.approx(radii[1])
        assert extent(sensors[0]) == pytest.approx(extent(sensors[1]), rel=0.05)
    else:
        adult = 1 - child
        assert radii[child] < 0.8 * radii[adult]
        assert extent(sensors[child]) < 0.8 * extent(sensors[adult])


@pytest.mark.parametrize("kind", ["inter", "intra"])
@pytest.mark.parametrize("children, child_head, child", CHILD_CASES)
def test_2d_child_outline_and_sensors_match(kind, children, child_head, child):
    epo = make_epochs(WHOLE_HEAD)
    n = len(WHOLE_HEAD)
    matrices = [np.zeros((n, n))] * (1 if kind == "inter" else 2)
    wrapper = getattr(viz, f"viz_2D_topomap_{kind}")
    ax = wrapper(
        epo, epo, *matrices, threshold=0.5, children=children, child_head=child_head
    )
    heads = sorted(
        (p for p in ax.patches if isinstance(p, Circle)), key=lambda p: p.center[0]
    )
    drawn = np.concatenate([line_points(line, "2d") for line in ax.get_lines()])
    check_heads(
        [np.array(p.center) for p in heads],
        [p.radius for p in heads],
        [drawn[:n], drawn[n:]],
        child,
    )


@pytest.mark.parametrize("kind", ["inter", "intra"])
@pytest.mark.parametrize("children, child_head, child", CHILD_CASES)
def test_3d_child_mesh_and_sensors_match(kind, children, child_head, child):
    epo = make_epochs(WHOLE_HEAD)
    n = len(WHOLE_HEAD)
    matrices = [np.zeros((n, n))] * (1 if kind == "inter" else 2)
    wrapper = getattr(viz, f"viz_3D_{kind}")
    ax = wrapper(
        epo, epo, *matrices, threshold=0.5, children=children, child_head=child_head
    )
    mesh = [line_points(line, "3d") for line in ax.get_lines()]
    # inter heads are apart along x (around 0), intra heads along y (0 and 0.5)
    axis, middle = (0, 0.0) if kind == "inter" else (1, 0.25)
    centres, radii = [], []
    for second in (False, True):
        head = np.concatenate(
            [m for m in mesh if (m[:, axis].mean() > middle) == second]
        )
        low, high = head[:, :2].min(axis=0), head[:, :2].max(axis=0)
        centres.append((low + high) / 2)
        radii.append((high - low).max() / 2)
    drawn = np.array([np.ravel(c._offsets3d) for c in ax.collections], dtype=float)
    check_heads(centres, radii, [drawn[:n], drawn[n:]], child)
