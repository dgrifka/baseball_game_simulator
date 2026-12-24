"""The spray chart: every ball a dot in one of five steps, on two equal fields.

The figures are checked live, with the Agg renderer, after the same band fit
the real save does. Text is measured in DejaVu Sans, which ships with
matplotlib and is the widest font in the style module's list, so a label that
fits here fits everywhere.
"""

import itertools

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.offsetbox import AnnotationBbox, OffsetImage  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
from matplotlib.text import Annotation, Text  # noqa: E402

from Simulator import style  # noqa: E402
from Simulator import visualizations as viz  # noqa: E402
from Simulator.constants import mlb_team_logos  # noqa: E402
from Simulator.game_simulator import calculate_total_bases  # noqa: E402

ALL_STARS = ('American League All-Stars', 'National League All-Stars')
FOOTER = 'Stadium dimensions are estimated for this visual'
PARKS = ['default', 'Oracle Park', 'Fenway Park', 'Wrigley Field']
STEP_VALUES = [0.1, 1.0, 2.0, 3.0, 3.9]          # one ball in each step


@pytest.fixture(autouse=True)
def dejavu_with_a_band(monkeypatch):
    """DejaVu Sans everywhere and a filled band; both restored afterwards."""
    monkeypatch.setattr(style, '_BODY_FONTS', ['DejaVu Sans'])
    saved = dict(style.PALETTE)
    style.PALETTE.update(band='#123456', title_ink='#FFFFFF', stamp_ink='#FFFFFF')
    with matplotlib.rc_context({'font.family': ['DejaVu Sans']}):
        yield
    style.PALETTE.clear()
    style.PALETTE.update(saved)
    plt.close('all')


@pytest.fixture(autouse=True)
def logos(monkeypatch):
    """Stand-in logos, so no test downloads one. Maps a team to its image's
    (height, width) in pixels, or to None for a logo that cannot be loaded."""
    shapes = {}

    def image(url, size, alpha):
        team = next(d['team'] for d in mlb_team_logos if d['logo_url'] == url)
        shape = shapes.get(team, (90, 90))
        if shape is None:
            return None
        rgba = np.zeros((*size, 4), dtype=np.uint8)
        rgba[5:5 + shape[0], 20:20 + shape[1]] = (200, 0, 0, 255)
        return OffsetImage(rgba)

    monkeypatch.setattr(viz, 'getImage', image)
    return shapes


class _SetPipeline:
    """Stand-in model: a ball's estimated bases are its launch speed less 100."""

    def predict_proba(self, features):
        homer = (float(features['hitData_launchSpeed'].iloc[0]) - 100) / 4
        return np.array([[1 - homer, 0.0, 0.0, 0.0, homer]])


def _ball(xbases, angle=0.0, feet=250.0, name='Pat Able', **changes):
    """One outcome tuple: a ball worth ``xbases``, ``feet`` out at ``angle``."""
    data = {
        'launch_speed': 100.0 + xbases,
        'launch_angle': 26.0,
        'total_distance': feet,
        'coord_x': viz.VERTEX_CALIBRATED_X + 50 * np.sin(np.radians(angle)),
        'coord_y': viz.VERTEX_CALIBRATED_Y - 50 * np.cos(np.radians(angle)),
        'bat_side': 'R',
        'temp_f': 72.0,
        'roof_closed': False,
        **changes,
    }
    return (data, 'single', name)


def _ball_at(x, y, xbases, name=''):
    """A ball whose dot lands at (x, y) in plot units."""
    return _ball(xbases, np.degrees(np.arctan2(x, y)),
                 np.hypot(x, y) / viz.FEET_TO_PLOT, name)


def _steps():
    return [_ball(v, angle) for v, angle in zip(STEP_VALUES, (-30, -15, 0, 15, 30))]


WALK = ('walk', 'walk', 'Pat Able')


@pytest.fixture
def draw(monkeypatch, tmp_path):
    """Draw the chart and hand back the live figure, its band already fitted."""
    def _draw(away=(), home=(), teams=('Dodgers', 'Giants'), venue='default',
              pipeline=_SetPipeline(), save=None):
        kept = {}

        def keep(fig, filepath, **kwargs):
            if save is None:
                style.fit_band_to_content(fig)
            else:
                style.finalize(fig, str(save), dpi=50)
            fig.canvas.draw()       # both of those left a cropped page behind
            kept['fig'] = fig

        monkeypatch.setattr(viz, 'finalize', keep)
        viz.spray_chart(list(home), list(away), teams[1], teams[0], 3, 4,
                        17.0, 69.0, 15.0, mlb_team_logos, '09/26/2026',
                        venue_name=venue, images_dir=str(tmp_path),
                        pipeline=pipeline)
        return kept['fig']
    return _draw


def _fields(fig):
    """The two fields, the visitor's first."""
    fields = [a for a in fig.axes if a.get_label() == 'field']
    assert len(fields) == 2
    return sorted(fields, key=lambda a: a.get_position().x0)


def _texts(fig):
    """Every text the figure really draws. The logo's axes draws none."""
    hidden = {id(t) for a in fig.axes if a.get_label() == 'watermark_logo'
              for t in a.findobj(Text)}
    return [t for t in fig.findobj(Text)
            if t.get_visible() and t.get_text().strip() and id(t) not in hidden]


def _parts(fig):
    """The two parts lines, the visitor's first."""
    lines = [t for t in _texts(fig) if 'in play worth' in t.get_text()]
    return [t.get_text() for t in sorted(lines, key=lambda t: _box(t).x0)]


def _dots(ax):
    """A field's dots in drawing order: (x, y, area, face color)."""
    (dots,) = ax.collections
    sizes, faces = dots.get_sizes(), dots.get_facecolors()
    return [(x, y, size, tuple(face[:3]))
            for (x, y), size, face in zip(dots.get_offsets(), sizes, faces)]


def _names(ax):
    return [t for t in ax.texts if isinstance(t, Annotation)]


def _fences(ax):
    """The fence distances: left, center, right."""
    return [t for t in ax.texts if t.get_text().endswith("'")]


def _box(artist):
    return artist.get_window_extent(artist.get_figure().canvas.get_renderer())


def _name_box(name):
    """The name's own box, without the line to its dot."""
    renderer = name.get_figure().canvas.get_renderer()
    name.update_positions(renderer)
    return Text.get_window_extent(name, renderer)


def _covers(box, ax, x, y, size):
    """Whether a box reaches into the dot of area ``size`` at (x, y)."""
    cx, cy = ax.transData.transform((x, y))
    radius = np.sqrt(size) / 2 * ax.figure.dpi / 72
    nearest = np.clip((cx, cy), (box.x0, box.y0), (box.x1, box.y1))
    return np.hypot(*(nearest - (cx, cy))) < radius


# --- the steps ---------------------------------------------------------------

@pytest.mark.parametrize('xbases, step', [
    (0.0, 0), (0.49, 0), (0.5, 1), (1.49, 1), (1.5, 2), (2.5, 3), (3.49, 3),
    (3.5, 4), (4.0, 4), (float('nan'), 0)])
def test_a_step_is_the_nearest_base_and_a_half_goes_up(xbases, step):
    assert viz._bases_step(xbases) == step


def test_five_different_colors_and_five_growing_dots():
    assert len(set(viz._step_colors())) == 5
    assert len(viz._DOT_DIAMETERS) == 5
    assert all(np.diff(viz._DOT_DIAMETERS) > 0)


def test_the_colors_are_read_when_the_chart_is_drawn(draw):
    style.PALETTE['hr'] = '#0000FF'
    assert viz._step_colors()[4] == to_rgb('#0000FF')
    away, _ = _fields(draw(away=_steps()))
    assert _dots(away)[-1][3] == pytest.approx(to_rgb('#0000FF'))


# --- the dots ----------------------------------------------------------------

def test_every_ball_is_a_dot_and_the_best_is_drawn_last(draw):
    fig = draw(away=_steps()[::-1], home=_steps())
    for ax in _fields(fig):
        dots = _dots(ax)
        assert len(dots) == 5
        for dot, color, diameter in zip(dots, viz._step_colors(), viz._DOT_DIAMETERS):
            assert dot[2] == pytest.approx(diameter ** 2)
            assert dot[3] == pytest.approx(color)
        assert ax.collections[0].get_linewidths()[0] > 0


def test_no_logo_sits_on_a_ball_and_there_is_no_color_bar(draw):
    fig = draw(away=_steps(), home=_steps())
    marks = [b for b in fig.findobj(AnnotationBbox) if b.findobj(OffsetImage)]
    assert len(marks) == 2                        # one in each team heading
    assert all(b.xycoords == 'axes fraction' and b.xy[1] == 1 for b in marks)
    assert sorted(a.get_label() for a in fig.axes) == [
        'field', 'field', 'title_strip', 'watermark_logo']


def test_the_legend_shows_the_dots_the_fields_use(draw):
    fig = draw(away=_steps(), home=_steps())
    circles = sorted(fig.findobj(Circle), key=lambda c: _box(c).x0)
    dots = _dots(_fields(fig)[0])
    assert len(circles) == 5
    for circle, (_, _, size, color) in zip(circles, dots):
        assert (2 * circle.get_radius()) ** 2 == pytest.approx(size)
        assert circle.get_facecolor()[:3] == pytest.approx(color)
    shown = [t for t in _texts(fig)
             if t.get_text() in ('Estimated bases', 'Out', '1B', '2B', '3B', 'HR')]
    assert [t.get_text() for t in sorted(shown, key=lambda t: _box(t).x0)] == [
        'Estimated bases', 'Out', '1B', '2B', '3B', 'HR']


# --- the parts line ----------------------------------------------------------

def test_the_parts_line_counts_and_sums_the_dots(draw):
    fig = draw(away=[_ball(0.592)] * 25 + [WALK] * 3, home=[_ball(1.2), WALK])
    assert _parts(fig) == ['25 balls in play worth 14.8 bases + 3 walks/HBP',
                           '1 ball in play worth 1.2 bases + 1 walk/HBP']


def test_a_team_with_nothing_still_gets_its_line(draw):
    assert _parts(draw()) == ['0 balls in play worth 0.0 bases + 0 walks/HBP'] * 2


@pytest.mark.parametrize('missing', [
    {'coord_x': None, 'coord_y': None},
    {'coord_x': float('nan'), 'coord_y': float('nan')},
    {'total_distance': None, 'launch_angle': None}])
def test_a_ball_with_no_landing_spot_is_left_out_of_everything(draw, missing):
    fig = draw(away=[_ball(1.0), _ball(2.0, **missing), _ball(1.5, angle=20)])
    assert _parts(fig)[0].startswith('2 balls in play worth 2.5 bases')
    assert len(_dots(_fields(fig)[0])) == 2


def test_a_ball_with_no_distance_is_placed_by_its_launch(draw):
    fig = draw(away=[_ball(1.0, total_distance=float('nan'))])
    ((x, y, _, _),) = _dots(_fields(fig)[0])
    feet = viz.calculate_landing_distance(101.0, 26.0)
    assert np.hypot(x, y) == pytest.approx(feet * viz.FEET_TO_PLOT)
    assert _parts(fig)[0].startswith('1 ball in play worth 1.0 bases')


def test_the_parts_line_agrees_with_the_real_model(draw):
    balls = [_ball(0, angle, feet, launch_speed=speed, launch_angle=launch,
                   venue_name='Oracle Park')
             for angle, feet, speed, launch in (
                 (-30, 410, 108, 27), (10, 330, 95, 38), (25, 180, 88, 12),
                 (-5, 60, 80, -8), (40, 300, 101, 20), (0, 395, 104, 30))]
    fig = draw(away=balls + [WALK], venue='Oracle Park', pipeline=None)
    total = calculate_total_bases(balls)['estimated_bases'].sum()
    assert _parts(fig)[0] == f'6 balls in play worth {total:.1f} bases + 1 walk/HBP'


def test_a_parts_line_wider_than_its_field_wraps_after_bases(draw, monkeypatch):
    monkeypatch.setattr(viz, '_line_ems', lambda text: 99.0)
    fig = draw(away=_steps(), home=_steps())
    assert _parts(fig) == ['5 balls in play worth 10.0 bases\n+ 0 walks/HBP'] * 2
    _assert_no_text_overlaps(fig)


# --- the headings ------------------------------------------------------------

def _heading_logos(ax):
    return [image for box in ax.findobj(AnnotationBbox)
            for image in box.findobj(OffsetImage)]


def test_the_heading_shows_the_logo_once_beside_the_name(draw):
    fig = draw(away=_steps(), home=_steps())
    for ax, team in zip(_fields(fig), ('Dodgers', 'Giants')):
        (logo,) = _heading_logos(ax)
        (name,) = [t for t in _texts(fig) if t.get_text() == team]
        assert name.get_fontweight() == 'bold'
        assert _box(logo).x1 < _box(name).x0
        assert _box(name).y0 > _box(ax).y1


def test_a_logo_that_cannot_be_loaded_is_left_out(draw, logos):
    logos['Dodgers'] = None
    fig = draw(away=_steps(), home=_steps())
    away, home = _fields(fig)
    assert _heading_logos(away) == [] and len(_heading_logos(home)) == 1
    (name,) = [t for t in _texts(fig) if t.get_text() == 'Dodgers']
    box, field = _box(name), _box(away)
    assert (box.x0 + box.x1) / 2 == pytest.approx((field.x0 + field.x1) / 2, abs=2)


# --- the names ---------------------------------------------------------------

EIGHT = [(-30, 370), (-10, 330), (14, 395), (36, 340),
         (-26, 215), (0, 230), (24, 180), (2, 110)]
SURNAMES = ['Able', 'Baker', 'Castillo', 'Delacruz', 'Ellsworth', 'Fernandez',
            'Goldschmidt', 'Hernandez']
VALUES = [1.1, 3.8, 1.3, 2.9, 1.2, 3.1, 2.2, 1.9]     # eight balls worth a name


def _eight(values):
    return [_ball(value, angle, feet, f'Pat {name}')
            for value, (angle, feet), name in zip(values, EIGHT, SURNAMES)]


def test_the_five_best_hit_balls_are_named(draw):
    fig = draw(away=_eight(VALUES), home=_eight(VALUES[::-1]))
    for ax, values in zip(_fields(fig), (VALUES, VALUES[::-1])):
        best = [SURNAMES[i] for i in np.argsort(values)[-5:]]
        assert sorted(n.get_text() for n in _names(ax)) == sorted(best)


def test_a_quiet_game_names_its_three_best(draw):
    away, home = _fields(draw(away=_eight(np.linspace(0.2, 0.9, 8))))
    assert sorted(n.get_text() for n in _names(away)) == sorted(SURNAMES[-3:])
    assert _names(home) == []


@pytest.mark.parametrize('seed', range(4))
def test_no_name_covers_a_well_hit_ball(draw, seed):
    rng = np.random.default_rng(seed)
    crowd = [_ball(v, angle, feet, f'Pat {name}') for v, angle, feet, name in zip(
        rng.uniform(0, 4, 30), rng.uniform(-44, 44, 30), rng.uniform(40, 420, 30),
        itertools.cycle(SURNAMES))]
    fig = draw(away=crowd, home=crowd[::-1])
    outs = viz._DOT_DIAMETERS[0] ** 2
    for ax in _fields(fig):
        assert _names(ax)
        for name in _names(ax):
            own = min(_dots(ax), key=lambda dot: np.hypot(*(np.subtract(dot[:2], name.xy))))
            for dot in [own, *(d for d in _dots(ax) if d[2] > outs * 1.01)]:
                assert not _covers(_name_box(name), ax, *dot[:3]), name.get_text()


def test_a_line_joins_each_name_to_its_own_dot(draw):
    fig = draw(away=_eight(VALUES))
    ax = _fields(fig)[0]
    lines = [ln.get_transform().transform(ln.get_xydata()) for ln in ax.lines[-5:]]
    dots = {(x, y): size for x, y, size, _ in _dots(ax)}
    for (start, end), name in zip(lines, _names(ax), strict=True):
        center = ax.transData.transform(name.xy)
        size = next(s for (x, y), s in dots.items() if np.allclose((x, y), name.xy))
        radius = np.sqrt(size) / 2 * fig.dpi / 72
        assert np.hypot(*(end - center)) == pytest.approx(radius, abs=1.5)
        box = _name_box(name)
        assert np.hypot(*(np.clip(start, box.min, box.max) - start)) < 8


@pytest.mark.parametrize('ring_value, drawn', [(0.05, ['Able']), (0.6, [])])
def test_a_name_may_cover_an_out_but_nothing_better(draw, ring_value, drawn):
    """One homer inside two rings of dots, so every spot for its name is taken."""
    rings = [_ball_at(r * np.cos(t), 60 + r * np.sin(t), ring_value)
             for r, count in ((9, 24), (15, 40))
             for t in np.linspace(0, 2 * np.pi, count, endpoint=False)]
    fig = draw(away=[_ball_at(0, 60, 3.9, 'Pat Able'), *rings])
    ax = _fields(fig)[0]
    assert [n.get_text() for n in _names(ax)] == drawn
    for name in _names(ax):
        assert any(_covers(_name_box(name), ax, x, y, size)
                   for x, y, size, _ in _dots(ax))


# --- the field ---------------------------------------------------------------

def _foul_lines(ax):
    """(white part, dark part) of the left and the right foul line."""
    straight = [ln for ln in ax.lines if len(ln.get_xdata()) == 2]
    white = [ln for ln in straight if ln.get_xdata()[0] == ln.get_ydata()[0] == 0]
    dark = [ln for ln in straight if ln not in white]
    return [(w, next(d for d in dark if np.sign(d.get_xdata()[1])
                     == np.sign(w.get_xdata()[1]))) for w in white]


@pytest.mark.parametrize('park', PARKS)
def test_foul_lines_are_dark_past_the_fence_and_miss_the_distances(draw, park):
    fig = draw(venue=park)
    dims = viz.STADIUM_DIMENSIONS.get(park, viz.DEFAULT_STADIUM_DIMENSIONS)
    deepest = max(d for _, d in dims) if isinstance(dims, list) else max(dims.values())
    for ax in _fields(fig):
        left, _, right = _fences(ax)
        lines = _foul_lines(ax)
        assert len(lines) == 2
        for (white, dark), text in zip(lines, (left, right)):
            fence = int(text.get_text()[:-1]) * viz.FEET_TO_PLOT
            end = white.get_xydata()[1]
            assert np.hypot(*end) == pytest.approx(fence)
            assert dark.get_xydata()[0] == pytest.approx(end)
            # 48 ft past the deepest fence, which is where the field's edge is.
            tip = dark.get_xydata()[1]
            assert np.hypot(*tip) == pytest.approx(deepest * viz.FEET_TO_PLOT + 12)
            assert abs(tip[0]) == pytest.approx(ax.get_xlim()[1])
            assert to_rgb(white.get_color()) == (1, 1, 1)
            assert max(to_rgb(dark.get_color())) < 0.4
            for line, other in itertools.product((white, dark), (left, right)):
                path = line.get_path().transformed(line.get_transform())
                assert not path.intersects_bbox(_box(other), filled=False)


@pytest.mark.parametrize('angle, feet', [(0, 480), (44, 520), (100, 60), (60, 330)])
def test_the_fields_grow_to_hold_the_farthest_ball(draw, angle, feet):
    fig = draw(away=[_ball(3.9, angle, feet)], home=_steps())
    away, home = _fields(fig)
    assert away.get_xlim() == home.get_xlim() and away.get_ylim() == home.get_ylim()
    ((x, y, size, _),) = _dots(away)
    cx, cy = away.transData.transform((x, y))
    radius = np.sqrt(size) / 2 * fig.dpi / 72
    field = _box(away)
    assert field.x0 <= cx - radius and cx + radius <= field.x1
    assert field.y0 <= cy - radius and cy + radius <= field.y1
    assert [n.get_text() for n in _names(away)] == ['Able']


# --- the whole image ---------------------------------------------------------

def _assert_no_text_overlaps(fig):
    boxes = [(t.get_text(), _box(t)) for t in _texts(fig)]
    for (a, box_a), (b, box_b) in itertools.combinations(boxes, 2):
        assert not box_a.overlaps(box_b), (a, b)


def test_the_old_shorthand_and_banned_dashes_are_gone(draw):
    fig = draw(away=[*_steps(), WALK], home=_steps())
    everything = ' '.join(t.get_text() for t in _texts(fig))
    assert FOOTER in everything
    for banned in ('BIP', 'BB/HBP', '\u2022', '\u2013', '\u2014', '\u2212'):
        assert banned not in everything


@pytest.mark.parametrize('teams', [('Dodgers', 'Giants'), ALL_STARS])
@pytest.mark.parametrize('park', ['default', 'Fenway Park', 'Wrigley Field'])
def test_no_two_texts_touch(draw, teams, park):
    fig = draw(away=[*_eight(VALUES), *[WALK] * 12], home=_eight(VALUES[::-1]),
               teams=teams, venue=park)
    assert all(len(_names(ax)) >= 3 for ax in _fields(fig))
    _assert_no_text_overlaps(fig)


@pytest.mark.parametrize('teams', [('Dodgers', 'Giants'), ALL_STARS])
def test_the_saved_image(draw, tmp_path, teams):
    """Text floor, dot floor, margins and shape, read off the saved PNG."""
    png, dpi = tmp_path / 'saved.png', 50
    fig = draw(away=_eight(VALUES), home=_eight(VALUES), teams=teams, save=png)
    pixels = mpimg.imread(png)[..., :3]
    height, width = pixels.shape[:2]
    to_phone = dpi / 72 * 390 / width             # points to px, shown 390 px wide

    for text in _texts(fig):
        assert text.get_fontsize() * to_phone >= 6.0, text.get_text()
    assert viz._DOT_DIAMETERS[0] * to_phone >= 3.0
    assert 2.5 <= viz._DOT_DIAMETERS[-1] / viz._DOT_DIAMETERS[0] <= 3.0

    band = np.abs(pixels - np.array(to_rgb('#123456'))).max(axis=2) < 0.02
    columns = np.nonzero(band.any(axis=0))[0]
    assert columns[0] <= 8 and columns[-1] >= width - 1 - 8
    assert 1.5 <= width / height <= 1.8
