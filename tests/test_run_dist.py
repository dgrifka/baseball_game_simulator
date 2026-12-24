"""The run chart: one row of bars per team, heights in simulated games out of 100.

The figures are checked live, with the Agg renderer, after the same band fit
the real save does. Text is measured in DejaVu Sans, which ships with
matplotlib and is the widest font in the style module's list, so a label that
fits here fits everywhere.
"""

import itertools
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.offsetbox import AnnotationBbox, OffsetImage  # noqa: E402
from matplotlib.text import Text  # noqa: E402

from Simulator import style  # noqa: E402
from Simulator import visualizations as viz  # noqa: E402
from Simulator.constants import mlb_team_logos, team_colors  # noqa: E402

N = 10_000
RUN_LABELS = [*map(str, range(10)), '10+']
ALL_STARS = ('American League All-Stars', 'National League All-Stars')
FOOTER = 'Solid bar = the actual score. Based on 10,000 simulated games.'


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


def _poisson(mean, seed):
    return np.random.default_rng(seed).poisson(mean, N)


def _runs(*games):
    """A run array holding ``games[i]`` simulated games of ``i`` runs."""
    return np.repeat(np.arange(len(games)), games)


@pytest.fixture
def draw(monkeypatch, tmp_path):
    """Draw the chart and hand back the live figure, its band already fitted."""
    def _draw(away='Dodgers', home='Giants', away_score=4, home_score=3,
              away_runs=None, home_runs=None, save=None):
        kept = {}

        def keep(fig, filepath, **kwargs):
            if save is None:
                style.fit_band_to_content(fig)
            else:
                style.finalize(fig, str(save), dpi=50)
            # Both of those draw a cropped page, which leaves the axis title
            # where the crop put it. One plain draw puts it back.
            fig.canvas.draw()
            kept['fig'] = fig

        monkeypatch.setattr(viz, 'finalize', keep)
        viz.run_dist(N,
                     _poisson(2.4, 1) if home_runs is None else home_runs,
                     _poisson(3.8, 2) if away_runs is None else away_runs,
                     home, away, home_score, away_score, 17.0, 69.0, 15.0,
                     '09/26/2026', images_dir=str(tmp_path))
        return kept['fig']
    return _draw


def _rows(fig):
    """The two rows of bars, top row first."""
    rows = [a for a in fig.axes if a.get_label() not in ('title_strip', 'watermark_logo')]
    return sorted(rows, key=lambda a: -a.get_position().y0)


def _texts(fig):
    """Every text the figure really draws. The logo's axes draws none."""
    hidden = {id(t) for a in fig.axes if a.get_label() == 'watermark_logo'
              for t in a.findobj(Text)}
    return [t for t in fig.findobj(Text)
            if t.get_visible() and t.get_text().strip() and id(t) not in hidden]


def _strings(artist):
    return [t.get_text() for t in artist.texts]


def _bars(ax):
    """{slot: bar} for the bars drawn in a row."""
    return {round(b.get_x() + b.get_width() / 2): b for b in ax.patches}


def _solid(ax, team):
    """The slots whose bar is filled with the team's own color."""
    color = to_rgb(team_colors[team][0])
    return [slot for slot, bar in _bars(ax).items()
            if bar.get_facecolor()[:3] == pytest.approx(color)]


def _count(ax):
    """The two lines of a row's count: the number, then 'of 100'."""
    number = [t for t in ax.texts if re.fullmatch(r'\d+|under 1', t.get_text())]
    unit = [t for t in ax.texts if t.get_text() == 'of 100']
    assert len(number) == len(unit) == 1
    return number[0], unit[0]


def _box(artist):
    return artist.get_window_extent(artist.get_figure().canvas.get_renderer())


# --- the numbers -----------------------------------------------------------

@pytest.mark.parametrize('runs', [
    _poisson(3.8, 7), _poisson(9.0, 8), np.full(N, 4), np.array([12, 15, 3, 0, 27, 10, 9])])
def test_games_of_100_are_whole_numbers_that_add_up(runs):
    games = viz._games_of_100(runs)
    assert len(games) == 11
    assert all(isinstance(g, int) and g >= 0 for g in games)
    assert sum(games) == 100


def test_games_of_100_on_one_value_and_past_ten():
    assert viz._games_of_100(np.full(N, 4)) == [0, 0, 0, 0, 100, 0, 0, 0, 0, 0, 0]
    assert viz._games_of_100(np.array([2, 10, 11, 25])) == [0, 0, 25] + [0] * 7 + [75]


def test_games_of_100_gives_the_leftover_to_the_largest_fraction():
    assert viz._games_of_100(_runs(3340, 3330, 3330)) == [34, 33, 33] + [0] * 8
    # Three equal thirds: the lower run total wins the tie.
    assert viz._games_of_100(np.array([0, 1, 2])) == [34, 33, 33] + [0] * 8


# --- the rows --------------------------------------------------------------

def test_one_row_per_team_with_the_visitor_on_top(draw):
    rows = _rows(draw())
    assert len(rows) == 2
    assert 'Dodgers' in _strings(rows[0]) and 'Giants' not in _strings(rows[0])
    assert 'Giants' in _strings(rows[1]) and 'Dodgers' not in _strings(rows[1])


def test_both_rows_share_the_run_axis_and_the_height_scale(draw):
    top, bottom = _rows(draw())
    for ax in (top, bottom):
        assert [t.get_text() for t in ax.get_xticklabels() if t.get_visible()] == RUN_LABELS
    assert top.get_ylim() == bottom.get_ylim()
    assert top.get_xlim() == bottom.get_xlim()
    a, b = top.get_position(), bottom.get_position()
    assert (a.x0, a.width, a.height) == pytest.approx((b.x0, b.width, b.height))


@pytest.mark.parametrize('away_runs, home_runs, ticks', [
    (_runs(7600, 1800, 600), _runs(2000, 5000, 3000), [20, 40, 60, 80]),
    (_runs(3000, 2800, 2200, 2000), _runs(2500, 2500, 2500, 2500), [10, 20, 30]),
    (np.full(N, 4), _runs(5000, 5000), [20, 40, 60, 80, 100])])
def test_the_height_labels_stop_at_the_tallest_bar(draw, away_runs, home_runs, ticks):
    for ax in _rows(draw(away_runs=away_runs, home_runs=home_runs)):
        assert list(ax.get_yticks()) == ticks


def test_bars_are_the_rounded_counts_and_one_is_solid(draw):
    away, home = _poisson(3.8, 2), _poisson(2.4, 1)
    top, bottom = _rows(draw(away_runs=away, home_runs=home))
    for ax, team, score, runs in ((top, 'Dodgers', 4, away), (bottom, 'Giants', 3, home)):
        want = {i: g for i, g in enumerate(viz._games_of_100(runs)) if g}
        assert {i: b.get_height() for i, b in _bars(ax).items()} == want
        assert _solid(ax, team) == [score]
        assert _count(ax)[0].get_text() == str(want[score])


def test_a_score_past_ten_makes_the_last_bar_solid(draw):
    top, _ = _rows(draw(away_score=12, away_runs=_poisson(9.0, 3)))
    assert _solid(top, 'Dodgers') == [10]
    assert 'Actual: 12 runs' in _strings(top)


# --- the words -------------------------------------------------------------

def test_the_words_on_the_chart(draw):
    words = [t.get_text() for t in _texts(draw())]
    for once in ('Actual: 4 runs', 'Actual: 3 runs', 'simulated games out of 100',
                 'Runs scored', FOOTER):
        assert words.count(once) == 1, once
    words = [t.get_text() for t in _texts(draw(away_score=1, home_score=0))]
    assert 'Actual: 1 run' in words and 'Actual: 0 runs' in words


def test_the_words_that_are_gone(draw):
    fig = draw()
    words = ' '.join(t.get_text() for t in _texts(fig))
    for gone in ('Frequency', 'Most Likely', '(Actual)', 'simulations', 'DTW'):
        assert gone not in words
    # em dash, en dash, minus sign
    assert not re.search('[\u2014\u2013\u2212]', words)
    assert not fig.legends and not any(a.get_legend() for a in fig.axes)


def test_the_footer_counts_the_games_passed_in(draw):
    fig = draw(away_runs=_runs(1000, 1500), home_runs=_runs(1500, 1000),
               away_score=1, home_score=0)
    assert any('Based on 2,500 simulated games.' in t.get_text() for t in _texts(fig))


@pytest.mark.parametrize('name, drawn', [
    ('Guardians', 'Guardians'), ('White Sox', 'White Sox'),
    ('Dominican Republic', 'Dominican\nRepublic'),
    ('American League All-Stars', 'AL'), ('National League All-Stars', 'NL'),
    # Too wide even on two lines, and it has no short form.
    ('Internationals Representatives', 'Internationals\nRepresentatives')])
def test_a_long_name_wraps_then_shortens(draw, name, drawn):
    top, _ = _rows(draw(away=name))
    assert drawn in _strings(top)


@pytest.mark.parametrize('name', sorted(set(team_colors) - set(ALL_STARS)))
def test_every_club_keeps_its_full_name_on_one_line(draw, name):
    fig = draw(away=name)
    top, _ = _rows(fig)
    label = [t for t in top.texts if t.get_text() == name]
    assert len(label) == 1
    left = min(_box(t).x0 for t in top.get_yticklabels())
    assert _box(label[0]).x1 < left


# --- the logos -------------------------------------------------------------

def _logos(ax):
    return [a.offsetbox for a in ax.artists if isinstance(a, AnnotationBbox)]


def _label(ax):
    """A row's two label texts: the team's name, then its actual score."""
    label = [t for t in ax.texts if t.get_ha() == 'left' and t.get_fontsize() >= 15]
    assert len(label) == 2 and label[1].get_text().startswith('Actual: ')
    return label


@pytest.mark.parametrize('teams', [('Dodgers', 'Giants'), ALL_STARS])
@pytest.mark.parametrize('shape', [(90, 90), (120, 60), (60, 90)])
def test_each_row_has_its_logo_above_the_name(draw, logos, teams, shape):
    logos.update({team: shape for team in teams})
    fig = draw(*teams)
    for ax in _rows(fig):
        logo, = _logos(ax)
        box = _box(logo)
        name = _box(_label(ax)[0])
        # The blank margin around the logo is cropped, so its left edge lines
        # up with the name and its shape is kept.
        assert box.x0 == pytest.approx(name.x0, abs=3)
        assert box.width / box.height == pytest.approx(shape[1] / shape[0], rel=0.03)
        assert box.height / fig.dpi == pytest.approx(viz._ROW_LOGO_IN, rel=0.02)
        assert box.y0 > name.y1
        assert _box(ax.patch).y0 < box.y0 and box.y1 < _box(ax.patch).y1
        assert box.x1 < min(_box(t).x0 for t in ax.get_yticklabels())
        assert not any(box.overlaps(_box(t)) for t in _texts(fig))


def test_a_two_line_name_clears_its_logo(draw, monkeypatch):
    entry = {'team': 'Dominican Republic', 'logo_url': mlb_team_logos[0]['logo_url']}
    monkeypatch.setattr(viz, 'mlb_team_logos', [entry])
    monkeypatch.setattr(viz.get_team_logo, '__defaults__', ({},))     # a fresh cache
    top, bottom = _rows(draw(away='Dominican Republic'))
    name, _ = _label(top)
    assert name.get_text() == 'Dominican\nRepublic'
    logo, = _logos(top)
    assert _box(logo).y0 > _box(name).y1 and _box(logo).y1 < _box(top.patch).y1
    assert _logos(bottom) == []                # a team with no logo listed


def test_a_missing_logo_leaves_the_name_centered_on_its_row(draw, logos):
    logos['Dodgers'] = None
    top, bottom = _rows(draw())
    assert _logos(top) == [] and len(_logos(bottom)) == 1
    name, actual = (_box(t) for t in _label(top))
    row = _box(top.patch)
    assert name.y0 > actual.y1
    assert (name.y1 + actual.y0) / 2 == pytest.approx((row.y0 + row.y1) / 2, abs=2)


# --- the count -------------------------------------------------------------

def test_a_tall_bar_holds_its_count(draw):
    for ax, score in zip(_rows(draw()), (4, 3)):
        bar = _box(_bars(ax)[score])
        for text in _count(ax):
            box = _box(text)
            assert bar.x0 < box.x0 and box.x1 < bar.x1
            assert bar.y0 < box.y0 and box.y1 < bar.y1


def test_the_count_reads_on_the_team_color(draw):
    for ax, team in zip(_rows(draw(*ALL_STARS)), ALL_STARS):
        ink = viz._contrast_text(team_colors[team][0])
        assert [t.get_color() for t in _count(ax)] == [ink, ink]


def _assert_count_above(ax, slot):
    """The count is over its bar and touches no bar in the row."""
    bars = _bars(ax)
    for text in _count(ax):
        assert _box(text).y0 > _box(bars[slot]).y1
        assert text.get_color() == style.PALETTE['text']
        for bar in bars.values():
            assert not _box(text).overlaps(_box(bar))


def test_a_short_bar_wears_its_count_on_top(draw):
    top, _ = _rows(draw(away_score=2, away_runs=_runs(4900, 4900, 200)))
    assert _bars(top)[2].get_height() == 2
    assert _count(top)[0].get_text() == '2'
    _assert_count_above(top, 2)


@pytest.mark.parametrize('runs, score', [
    (_runs(2000, 5000, 3000), 9),             # no simulated game got there
    (_runs(2000, 5000, 3000), 14),            # nor to ten or more
    (_runs(60, 3380, 3380, 3180), 0),         # 0.6 of 100, rounded down to 0
    (_runs(40, 3330, 6630), 0)])              # 0.4 of 100, rounded up to 1
def test_a_score_that_almost_never_came_up_reads_under_1(draw, runs, score):
    top, _ = _rows(draw(away_score=score, away_runs=runs))
    slot = min(score, 10)
    assert _solid(top, 'Dodgers') == [slot]
    assert _bars(top)[slot].get_height() == 0.5
    assert _count(top)[0].get_text() == 'under 1'
    _assert_count_above(top, slot)
    others = {i: g for i, g in enumerate(viz._games_of_100(runs)) if g and i != slot}
    assert {i: b.get_height() for i, b in _bars(top).items() if i != slot} == others


def test_the_tallest_bar_leaves_room_for_a_count(draw):
    """Both rows, with every simulated game on one total in one of them."""
    fig = draw(away_runs=np.full(N, 4), away_score=4, home_score=9)
    top, bottom = _rows(fig)
    assert _count(top)[0].get_text() == '100'
    for ax in (top, bottom):
        for text in _count(ax):
            assert _box(text).y1 <= _box(ax.patch).y1


# --- the whole figure ------------------------------------------------------

@pytest.mark.parametrize('teams', [('Dodgers', 'Giants'), ALL_STARS])
def test_every_text_clears_the_phone_floor(draw, teams, tmp_path):
    """At least 6 px tall when the saved image is shown 390 px wide."""
    out = tmp_path / 'chart.png'
    fig = draw(*teams, save=out)
    width = plt.imread(out).shape[1]
    for text in _texts(fig):
        assert text.get_fontsize() * 50 / 72 * 390 / width >= 6.0, text.get_text()


@pytest.mark.parametrize('teams', [('Dodgers', 'Giants'), ALL_STARS])
@pytest.mark.parametrize('scores', [(4, 3), (0, 10)])
def test_no_two_texts_overlap(draw, teams, scores):
    boxes = [(t.get_text(), _box(t)) for t in _texts(draw(*teams, *scores))]
    for (name, box), (other, box_b) in itertools.combinations(boxes, 2):
        assert not box.overlaps(box_b), f'{name!r} overlaps {other!r}'
