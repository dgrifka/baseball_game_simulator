"""The Estimated Bases legend lives below the title strip, not inside it.

``spray_chart`` mounts a horizontal colorbar plus an ``Estimated Bases`` label
and an ``Out/1B/2B/3B/HR`` row between the title strip and the two field axes.
Those three pieces were positioned with literals chosen for the old cream
header (``0.808`` / ``0.852``), so once the strip became a filled band they
straddled its bottom edge: dark label text on the band, the bar half in and
half out.

These tests pin the legend to the strip's own geometry — everything below the
band's bottom edge, above the team headings — and check it with the Agg
renderer on both the default palette and a filled band.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from Simulator import visualizations as viz  # noqa: E402
from Simulator.style import PALETTE  # noqa: E402

OUTCOME_LABELS = ('Out', '1B', '2B', '3B', 'HR')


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

    label = [t for t in fig.texts if t.get_text() == 'Estimated Bases']
    assert len(label) == 1, f"expected one legend label, found {len(label)}"

    outcome_row = [t for t in fig.texts if t.get_text() in OUTCOME_LABELS]
    assert len(outcome_row) == len(OUTCOME_LABELS), (
        f"expected {len(OUTCOME_LABELS)} outcome labels, found {len(outcome_row)}"
    )

    headings = [a.title for a in fig.axes if a.get_title()]
    assert headings, "expected at least one team heading"

    # The colorbar axes is the only one whose height is a sliver.
    bars = [a for a in fig.axes
            if 0 < a.get_position().height < 0.05 and a.get_position().width > 0.2]
    assert len(bars) == 1, f"expected one colorbar axes, found {len(bars)}"

    # The header's own bottom edge, read off the strip it reserved.
    strips = [a for a in fig.axes if a.get_label() == 'title_strip']
    assert len(strips) == 1, f"expected one title strip, found {len(strips)}"

    return {
        'strip_bottom': strips[0].get_position().y0,
        'label': frac(label[0]),
        'bar': bars[0].get_position(),
        'outcomes': [frac(t) for t in outcome_row],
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
    label, bar, strip_bottom = boxes['label'], boxes['bar'], boxes['strip_bottom']

    assert label.y1 < strip_bottom - 0.01, (
        f"legend label top at {label.y1:.4f} is not clear of the strip bottom "
        f"({strip_bottom:.4f})"
    )
    assert bar.y1 < label.y0, (
        f"colorbar top at {bar.y1:.4f} overlaps the label bottom ({label.y0:.4f})"
    )

    lowest_legend = min(b.y0 for b in boxes['outcomes'])
    highest_heading = max(b.y1 for b in boxes['headings'])
    assert lowest_legend > highest_heading, (
        f"outcome row bottom at {lowest_legend:.4f} collides with the tallest "
        f"team heading top ({highest_heading:.4f})"
    )


def test_legend_sits_below_the_strip_on_the_default_palette(spray_boxes):
    _assert_legend_below_strip(spray_boxes())


def test_legend_sits_below_the_strip_with_a_filled_band(spray_boxes, banded_palette):
    _assert_legend_below_strip(spray_boxes())


# --- Player-name labels vs the fence distance texts -------------------------

def _fence_anchor_plot_xy(angle_deg, dist_ft):
    """Plot coords of a fence distance label, mirroring draw_baseball_field."""
    angle_rad = np.radians(90 - angle_deg)
    label_dist = dist_ft * viz.FEET_TO_PLOT + 6
    return label_dist * np.cos(angle_rad), label_dist * np.sin(angle_rad)


def _ball_at_right_field_fence_label(name, extra_ft=0.0):
    """A batted ball that lands on the right-field distance text.

    Spray angle 45 degrees (the right-field line) by construction: the
    calibrated rendering vertex is (127.4, 215.0), so equal x and y deltas
    give a 45-degree angle. The distance is the fence distance plus the same
    6 plot units draw_baseball_field pushes its label past the fence.
    """
    rf_dist_ft = viz.DEFAULT_STADIUM_DIMENSIONS[-1][1]
    total_distance = rf_dist_ft + 6 / viz.FEET_TO_PLOT + extra_ft
    data = {
        'launch_speed': 104.0,
        'launch_angle': 28.0,
        'total_distance': total_distance,
        'coord_x': viz.VERTEX_CALIBRATED_X + 50.0,
        'coord_y': viz.VERTEX_CALIBRATED_Y - 50.0,
        'bat_side': 'R',
        'temp_f': 72.0,
        'roof_closed': False,
    }
    return (data, 'home_run', name)


def _label_boxes(fig):
    """(name-label boxes, fence-text boxes) in display pixels, per field axes."""
    renderer = fig.canvas.get_renderer()
    field_axes = [a for a in fig.axes if a.get_title()]
    per_axes = []
    for ax in field_axes:
        names, fences = [], []
        for text in ax.texts:
            box = text.get_window_extent(renderer=renderer)
            if isinstance(text, matplotlib.text.Annotation):
                names.append((text.get_text(), box))
            elif text.get_text().endswith("'"):
                fences.append((text.get_text(), box))
        per_axes.append((names, fences))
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
    """A wall-scraper's name must not be drawn over the 335' text."""
    for names, fences in fence_collision_boxes:
        assert fences, "expected the fence distance texts to be drawn"
        for name, name_box in names:
            for fence, fence_box in fences:
                assert not name_box.overlaps(fence_box), (
                    f"label {name!r} overlaps the {fence} fence text"
                )


def test_name_labels_never_sit_on_each_other(fence_collision_boxes):
    """Stacked wall-scrapers get separated, or dropped — never overprinted."""
    for names, _ in fence_collision_boxes:
        for i, (name_a, box_a) in enumerate(names):
            for name_b, box_b in names[i + 1:]:
                assert not box_a.overlaps(box_b), (
                    f"labels {name_a!r} and {name_b!r} overlap"
                )
