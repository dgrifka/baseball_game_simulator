"""The spray chart's legend has its own lane, and names miss the fence texts.

``spray_chart`` draws one row under the header, ``Estimated bases`` and then
the five dots labeled ``Out/1B/2B/3B/HR``, and the team headings below that.
These tests pin the whole row to clear air, below the header band's bottom
edge and above the headings, and check it with the Agg renderer on both the
default palette and a filled band.

The second half covers balls that land beside a corner fence distance: the
hitter's name may not sit on that text or on another name.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
from matplotlib.text import Text  # noqa: E402

from Simulator import visualizations as viz  # noqa: E402
from Simulator.style import PALETTE  # noqa: E402

OUTCOME_LABELS = ('Out', '1B', '2B', '3B', 'HR')


@pytest.fixture(autouse=True)
def no_logo_downloads(monkeypatch):
    monkeypatch.setattr(viz, 'getImage', lambda *a, **k: None)


class _FixedPipeline:
    """Stand-in model: every batted ball is a 3.35-expected-base scorcher.

    Deterministic and instant — these tests are about geometry, and loading
    the real pickle would make them a model test by accident.
    """

    def predict_proba(self, features):
        return np.array([[0.05, 0.05, 0.10, 0.10, 0.70]])


def _ball(name, coord_x, coord_y):
    """One (outcome_dict, _, player_name) tuple in the shape outcomes() emits."""
    data = {
        'launch_speed': 102.0,
        'launch_angle': 26.0,
        'total_distance': 400.0,
        'coord_x': coord_x,
        'coord_y': coord_y,
        'bat_side': 'R',
        'temp_f': 72.0,
        'roof_closed': False,
    }
    return (data, 'home_run', name)


def _measure(fig):
    """Draw the figure and return the artist boxes this module asserts on.

    Everything comes back in figure fractions so the assertions can be
    written against the strip geometry directly.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()

    def frac(artist):
        return artist.get_window_extent(renderer=renderer).transformed(inv)

    texts = [t for t in fig.findobj(Text) if t.get_visible()]
    label = [t for t in texts if t.get_text() == 'Estimated bases']
    assert len(label) == 1, f"expected one legend title, found {len(label)}"

    outcome_row = [t for t in texts if t.get_text() in OUTCOME_LABELS]
    assert len(outcome_row) == len(OUTCOME_LABELS), (
        f"expected {len(OUTCOME_LABELS)} outcome labels, found {len(outcome_row)}"
    )

    dots = fig.findobj(Circle)
    assert len(dots) == len(OUTCOME_LABELS), (
        f"expected {len(OUTCOME_LABELS)} legend dots, found {len(dots)}"
    )

    headings = [t for t in texts if t.get_text() in ('Tigers', 'White Sox')]
    assert len(headings) == 2, "expected two team headings"

    # The header's own bottom edge, read off the strip it reserved.
    strips = [a for a in fig.axes if a.get_label() == 'title_strip']
    assert len(strips) == 1, f"expected one title strip, found {len(strips)}"

    return {
        'strip_bottom': strips[0].get_position().y0,
        'legend': [frac(a) for a in (*label, *outcome_row, *dots)],
        'headings': [frac(t) for t in headings],
    }


@pytest.fixture
def spray_boxes(monkeypatch, tmp_path):
    """Render a two-ball-per-side spray chart; return the measured boxes.

    ``finalize`` is swapped out so nothing is written to disk and the figure
    is measured while it is still alive (``spray_chart`` closes it on the way
    out).
    """
    def _render():
        captured = {}

        def fake_finalize(fig, filepath, **kwargs):
            captured['boxes'] = _measure(fig)
            return filepath

        monkeypatch.setattr(viz, 'finalize', fake_finalize)

        home = [_ball('Riley Greene', 100.0, 80.0), _ball('Spencer Torkelson', 150.0, 95.0)]
        away = [_ball('Luis Robert', 95.0, 85.0), _ball('Andrew Vaughn', 160.0, 100.0)]
        viz.spray_chart(home, away, 'Tigers', 'White Sox', 3, 1,
                        55.0, 40.0, 5.0, [], '09/19/2026',
                        images_dir=str(tmp_path), pipeline=_FixedPipeline())
        return captured['boxes']

    return _render


@pytest.fixture
def banded_palette():
    """Palette with a filled band, restored afterwards."""
    saved = dict(PALETTE)
    PALETTE.update(band='#123456', title_ink='#FFFFFF')
    yield
    PALETTE.clear()
    PALETTE.update(saved)


def _assert_legend_below_strip(boxes):
    strip_bottom = boxes['strip_bottom']
    legend_top = max(b.y1 for b in boxes['legend'])
    assert legend_top < strip_bottom - 0.01, (
        f"legend top at {legend_top:.4f} is not clear of the strip bottom "
        f"({strip_bottom:.4f})"
    )

    legend_bottom = min(b.y0 for b in boxes['legend'])
    highest_heading = max(b.y1 for b in boxes['headings'])
    assert legend_bottom > highest_heading, (
        f"legend bottom at {legend_bottom:.4f} collides with the tallest "
        f"team heading top ({highest_heading:.4f})"
    )


def test_legend_sits_below_the_strip_on_the_default_palette(spray_boxes):
    _assert_legend_below_strip(spray_boxes())


def test_legend_sits_below_the_strip_with_a_filled_band(spray_boxes, banded_palette):
    _assert_legend_below_strip(spray_boxes())


# --- Player-name labels vs the fence distance texts -------------------------

def _fence_anchor_plot_xy(side, dist_ft):
    """Plot coords of a corner distance's top inner corner, mirroring
    draw_baseball_field. ``side`` is -1 for left field and 1 for right."""
    fence = np.sqrt(0.5) * dist_ft * viz.FEET_TO_PLOT
    beside = np.sqrt(0.5) * viz._FENCE_TEXT_GAP / 2
    return side * (fence + beside), fence - beside


def _ball_at_right_field_fence_label(name, extra_ft=0.0):
    """A batted ball that lands on the right-field distance text.

    The text hangs below and outside its anchor and is about 13 plot units
    wide and 5 tall, so its middle is 6 to the right and 3 down from there.
    The coordinates point at that spot from the calibrated rendering vertex.
    """
    x, y = _fence_anchor_plot_xy(1, viz.DEFAULT_STADIUM_DIMENSIONS[-1][1])
    x, y = x + 6, y - 3
    data = {
        'launch_speed': 104.0,
        'launch_angle': 28.0,
        'total_distance': np.hypot(x, y) / viz.FEET_TO_PLOT + extra_ft,
        'coord_x': viz.VERTEX_CALIBRATED_X + x,
        'coord_y': viz.VERTEX_CALIBRATED_Y - y,
        'bat_side': 'R',
        'temp_f': 72.0,
        'roof_closed': False,
    }
    return (data, 'home_run', name)


def _label_boxes(fig):
    """(name boxes, fence-text boxes, dot centers) in display pixels, per field."""
    renderer = fig.canvas.get_renderer()
    field_axes = [a for a in fig.axes if a.get_label() == 'field']
    assert len(field_axes) == 2
    per_axes = []
    for ax in field_axes:
        names, fences = [], []
        for text in ax.texts:
            box = text.get_window_extent(renderer=renderer)
            if isinstance(text, matplotlib.text.Annotation):
                names.append((text.get_text(), box))
            elif text.get_text().endswith("'"):
                fences.append((text.get_text(), box))
        dots = ax.transData.transform(ax.collections[0].get_offsets())
        per_axes.append((names, fences, dots))
    return per_axes


@pytest.fixture
def fence_collision_boxes(monkeypatch, tmp_path):
    """Render a chart whose notable balls all land on the right-field text."""
    captured = {}

    def fake_finalize(fig, filepath, **kwargs):
        fig.canvas.draw()
        captured['per_axes'] = _label_boxes(fig)
        return filepath

    monkeypatch.setattr(viz, 'finalize', fake_finalize)

    home = [_ball_at_right_field_fence_label('Dingler'),
            _ball_at_right_field_fence_label('Greene', extra_ft=6.0),
            _ball_at_right_field_fence_label('Torkelson', extra_ft=12.0)]
    away = [_ball_at_right_field_fence_label('Vargas'),
            _ball_at_right_field_fence_label('Montgomery', extra_ft=6.0)]
    viz.spray_chart(home, away, 'Tigers', 'White Sox', 3, 1,
                    55.0, 40.0, 5.0, [], '09/19/2026',
                    images_dir=str(tmp_path), pipeline=_FixedPipeline())
    return captured['per_axes']


def test_name_labels_never_sit_on_a_fence_distance_text(fence_collision_boxes):
    """A wall-scraper's name must not be drawn over the corner distance."""
    for names, fences, dots in fence_collision_boxes:
        assert names, "expected at least one name to find a clear spot"
        assert len(fences) == 3, "expected the fence distance texts to be drawn"
        assert any(box.contains(*dot) for _, box in fences for dot in dots), (
            "expected a ball on a fence distance text")
        for name, name_box in names:
            for fence, fence_box in fences:
                assert not name_box.overlaps(fence_box), (
                    f"label {name!r} overlaps the {fence} fence text"
                )


def test_name_labels_never_sit_on_each_other(fence_collision_boxes):
    """Stacked wall-scrapers get separated, or dropped — never overprinted."""
    for names, _, _ in fence_collision_boxes:
        for i, (name_a, box_a) in enumerate(names):
            for name_b, box_b in names[i + 1:]:
                assert not box_a.overlaps(box_b), (
                    f"labels {name_a!r} and {name_b!r} overlap"
                )
