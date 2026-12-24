"""The player contributions chart: hitters by bases, pitchers by bases saved.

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
from matplotlib.offsetbox import AnnotationBbox, OffsetImage  # noqa: E402
from matplotlib.text import Annotation, Text  # noqa: E402

from Simulator import style  # noqa: E402
from Simulator import visualizations as viz  # noqa: E402
from Simulator.constants import mlb_team_logos  # noqa: E402

RATES = {'starter': 0.6, 'reliever': 0.5}
ALL_STARS = ('American League All-Stars', 'National League All-Stars')
HITTING = 'Hitting: estimated bases'
SAVED = 'Pitching: bases saved vs a replacement arm'
ALLOWED = 'Pitching: bases allowed'
MEANING = ('Bases saved: what a replacement pitcher would have allowed to the '
           'same batters, minus what this pitcher allowed.')
LOGO_RED = (200, 0, 0)
PHOTO_BLUE = (0, 0, 200)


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
        rgba[5:5 + shape[0], 20:20 + shape[1]] = (*LOGO_RED, 255)
        return OffsetImage(rgba)

    monkeypatch.setattr(viz, 'getImage', image)
    return shapes


@pytest.fixture(autouse=True)
def no_downloads(monkeypatch):
    """The chart's own photo loader fails the test unless a test replaces it."""
    def loader(player_id, size=80):
        pytest.fail('the chart loaded a photo itself')
    monkeypatch.setattr(viz, '_load_headshot', loader)


class _Game:
    """Outcome tuples for the two teams, with each ball's bases priced here."""

    def __init__(self):
        self.outcomes = {'home': [], 'away': []}
        self.bases = {'home': {}, 'away': {}}

    def add(self, side, hitter, pitcher=None, balls=(), walks=0, outs=0):
        """``side`` bats. ``balls`` holds the estimated bases of each ball."""
        tail = () if pitcher is None else (pitcher,)
        for value in balls:
            play_id = f'{side}-{len(self.bases[side])}'
            self.bases[side][play_id] = value
            self.outcomes[side].append(
                ({'launch_speed': 100.0, 'play_id': play_id}, 'single', hitter, *tail))
        self.outcomes[side] += [('walk', 'walk', hitter, *tail)] * walks
        self.outcomes[side] += [('strikeout', 'strikeout', hitter, *tail)] * outs
        return self


def _full_game(hitters=12, pitchers=10):
    """A game with this many hitters, and pitchers on both sides of zero."""
    game = _Game()
    for i in range(hitters):
        side = 'away' if i % 2 else 'home'
        game.add(side, f'Hitter Number{i:02d}', balls=[3.4 - 0.2 * i], walks=i % 3)
    for i in range(pitchers):
        side = 'away' if i % 2 else 'home'
        game.add(side, 'Hitter Number00' if side == 'home' else 'Hitter Number01',
                 f'Pitcher Number{i:02d}', balls=[0.4 * i], outs=4)
    return game


@pytest.fixture
def draw(monkeypatch, tmp_path):
    """Draw the chart and hand back the live figure, its band already fitted."""
    def _draw(game, away='Dodgers', home='Giants', save=None, **kwargs):
        kept = {}

        def keep(fig, filepath, **_):
            if save is None:
                style.fit_band_to_content(fig)
            else:
                style.finalize(fig, str(save), dpi=50)
            fig.canvas.draw()       # both of those left a cropped page behind
            kept['fig'], kept['path'] = fig, filepath

        monkeypatch.setattr(viz, 'finalize', keep)
        result = viz.player_contribution_chart(
            game.outcomes['home'], game.outcomes['away'], home, away, 3, 4,
            17.0, 69.0, 15.0, mlb_team_logos, '09/26/2026',
            images_dir=str(tmp_path), precomputed_home=game.bases['home'],
            precomputed_away=game.bases['away'], **kwargs)
        assert result is None
        assert kept['path'].endswith('_4-3--69-17_player_contributions.png')
        return kept['fig']
    return _draw


def _panel(fig, name):
    panel, = [a for a in fig.axes if a.get_label() == name]
    return panel


def _texts(fig):
    """Every text the figure really draws. The logo's axes draws none."""
    hidden = {id(t) for a in fig.axes if a.get_label() == 'watermark_logo'
              for t in a.findobj(Text)}
    return [t for t in fig.findobj(Text)
            if t.get_visible() and t.get_text().strip() and id(t) not in hidden]


def _words(fig):
    return [t.get_text() for t in _texts(fig)]


def _box(artist):
    return artist.get_window_extent(artist.get_figure().canvas.get_renderer())


def _rows(ax):
    """The strings of each row, top row first, left to right."""
    rows = {}
    for text in ax.texts:
        spot = text.xy if isinstance(text, Annotation) else text.get_position()
        rows.setdefault(round(spot[1]), []).append(text)
    return [[t.get_text() for t in sorted(rows[i], key=lambda t: _box(t).x0)]
            for i in sorted(rows)]


def _names(ax):
    return [row[0] for row in _rows(ax)]


def _marks(ax):
    """{row: the color in the middle of its picture}."""
    return {round(a.xy[1]): tuple(np.asarray(a.offsetbox.get_data())[
                a.offsetbox.get_data().shape[0] // 2,
                a.offsetbox.get_data().shape[1] // 2, :3])
            for a in ax.artists if isinstance(a, AnnotationBbox)}


# --- bases saved -----------------------------------------------------------

@pytest.mark.parametrize('faced, allowed, start, saved', [
    (16, 6.8, 15, 0.6 * 16 - 6.8),
    (5, 4.6, 15, 0.5 * 5 - 4.6),
    (15, 0.0, 15, 9.0),                  # exactly at the switch: a starter
    (14, 0.0, 15, 7.0),                  # one under it: a reliever
    (14, 0.0, 14, 8.4),                  # the switch moves
    (15, 0.0, 16, 7.5)])
def test_bases_saved_uses_the_rate_for_the_workload(faced, allowed, start, saved):
    pitcher = {'bf': faced, 'total': allowed}
    assert viz._bases_saved(pitcher, RATES, start) == pytest.approx(saved)


def _pitchers(*rows):
    """``(name, batters faced, bases allowed)`` rows as the chart tallies them."""
    return {(name, 'Giants'): {'bf': faced, 'total': allowed, 'walks': 0,
                               'batted_balls': allowed}
            for name, faced, allowed in rows}


def _kept(*rows, **kwargs):
    return [name for (name, _), _ in
            viz._rank_by_bases_saved(_pitchers(*rows), RATES, 15, **kwargs)]


def test_ten_or_fewer_pitchers_all_stay_best_first():
    assert _kept(('B', 4, 2.0), ('A', 4, 1.0), ('C', 4, 5.0)) == ['A', 'B', 'C']


def test_past_ten_the_largest_in_either_direction_stay():
    # Saved: 2.0 less the bases allowed. P00 is +2.0, P11 is -3.5, and the two
    # closest to zero are P04 (0.0) and P05 (-0.5).
    rows = [(f'P{i:02d}', 4, 0.5 * i) for i in range(12)]
    kept = _kept(*rows)
    assert len(kept) == 10
    assert kept[0] == 'P00' and kept[-1] == 'P11'
    assert kept == sorted(kept)
    # +0.5 and -0.5 are equally far from zero, face the same batters, and the
    # name decides: P03 stays, P05 goes with P04.
    assert 'P03' in kept and 'P04' not in kept and 'P05' not in kept


def test_a_tie_goes_to_more_batters_then_to_the_name():
    even = [('Zed', 6, 2.0), ('Abe', 4, 1.0), ('Moe', 4, 1.0)]   # all +1.0
    assert _kept(*even) == ['Zed', 'Abe', 'Moe']
    assert _kept(*even, limit=2) == ['Zed', 'Abe']
    # The same tie across zero: +1.0 off 4 batters, -1.0 off 6.
    assert _kept(('Up', 4, 1.0), ('Down', 6, 4.0), limit=1) == ['Down']


@pytest.mark.parametrize('value, printed', [
    (2.58, '+2.6'), (-1.96, '-2.0'), (0.0, '0.0'), (0.04, '0.0'), (-0.04, '0.0'),
    (-0.0, '0.0'), (0.06, '+0.1'), (-0.06, '-0.1'), (12.34, '+12.3')])
def test_a_value_prints_with_its_sign_and_zero_with_none(value, printed):
    assert viz._signed_bases(value) == printed


# --- the pitching panel ----------------------------------------------------

def _duel():
    """Two starters and two relievers with round numbers."""
    game = _Game()
    game.add('home', 'Sam Bat', 'Ace Starter', balls=[4.0], outs=15)     # +5.6
    game.add('home', 'Sam Bat', 'Even Steven', balls=[1.0], outs=1)      # 0.0
    game.add('away', 'Pat Bat', 'Rough Night', balls=[4.5], outs=4)      # -2.0
    game.add('away', 'Pat Bat', 'Quick Out', walks=1, outs=3)            # +1.0
    return game


def test_the_panel_ranks_bases_saved(draw):
    fig = draw(_duel(), replacement_rates=RATES)
    assert _rows(_panel(fig, 'pitching')) == [
        ['A. Starter', '16 BF', '+5.6'], ['Q. Out', '4 BF', '+1.0'],
        ['E. Steven', '2 BF', '0.0'], ['R. Night', '5 BF', '-2.0']]
    words = _words(fig)
    assert words.count(SAVED) == 1 and words.count(MEANING) == 1
    assert ALLOWED not in words


def test_starter_min_batters_reaches_the_panel(draw):
    fig = draw(_duel(), replacement_rates=RATES, starter_min_batters=17)
    assert _rows(_panel(fig, 'pitching'))[0] == ['A. Starter', '16 BF', '+4.0']


def test_bars_leave_zero_in_the_direction_of_the_value(draw):
    ax = _panel(draw(_duel(), replacement_rates=RATES), 'pitching')
    assert [b.get_x() for b in ax.patches] == [0, 0, 0, 0]
    assert [b.get_width() for b in ax.patches] == pytest.approx([5.6, 1.0, 0.0, -2.0])
    zero = ax.transData.transform((0, 0))[0]
    for text in ax.texts:
        if text.get_text() == '-2.0':
            assert _box(text).x1 < ax.transData.transform((-2.0, 0))[0]
        elif re.fullmatch(r'\+?\d\.\d', text.get_text()):
            assert _box(text).x0 > zero


@pytest.mark.parametrize('rates', [
    None, {}, {'starter': 0.6}, {'starter': 0.6, 'reliever': float('nan')},
    {'starter': 0.0, 'reliever': 0.5}, {'starter': 0.6, 'reliever': -0.1},
    {'starter': 0.6, 'reliever': float('inf')}, {'starter': 'x', 'reliever': 0.5},
    {'starter': None, 'reliever': 0.5}, 0.6])
def test_without_usable_rates_the_panel_shows_bases_allowed(draw, capsys, rates):
    fig = draw(_duel(), replacement_rates=rates)
    assert _rows(_panel(fig, 'pitching')) == [
        ['R. Night', '5 BF', '4.5'], ['A. Starter', '16 BF', '4.0'],
        ['E. Steven', '2 BF', '1.0'], ['Q. Out', '4 BF', '1.0']]
    words = _words(fig)
    assert ALLOWED in words and SAVED not in words and MEANING not in words
    assert ('replacement_rates' in capsys.readouterr().out) == (rates is not None)


def test_bases_allowed_keeps_the_ten_who_allowed_most(draw):
    ax = _panel(draw(_full_game(pitchers=13)), 'pitching')
    assert _names(ax) == [f'P. Number{i:02d}' for i in range(12, 2, -1)]


def test_the_panel_keeps_ten_of_thirteen(draw):
    ax = _panel(draw(_full_game(pitchers=13), replacement_rates=RATES), 'pitching')
    assert len(_rows(ax)) == 10
    assert _names(ax)[0] == 'P. Number00' and _names(ax)[-1] == 'P. Number12'


# --- the hitting panel -----------------------------------------------------

def test_a_hitter_prints_each_number_once(draw):
    game = _Game()
    game.add('home', 'Both Parts', balls=[1.5], walks=1, outs=1)
    game.add('home', 'Only Contact', balls=[1.2, 1.1])
    game.add('away', 'Only Walks', walks=2)
    ax = _panel(draw(game), 'hitting')
    assert _rows(ax) == [['B. Parts', '3 PA', '1.5', '1', '2.5'],
                         ['O. Contact', '2 PA', '2.3'],
                         ['O. Walks', '2 PA', '2.0']]


def test_a_part_too_short_for_its_number_goes_without(draw):
    game = _Game().add('home', 'Tiny Contact', balls=[0.04], walks=1)
    game.add('away', 'Long Bar', balls=[4.0, 4.0])
    ax = _panel(draw(game), 'hitting')
    assert _rows(ax)[1] == ['T. Contact', '2 PA', '1', '1.0']
    for text in ax.texts:
        if text.get_text() == '1':
            box = _box(text)
            assert any(_box(b).x0 < box.x0 and box.x1 < _box(b).x1 for b in ax.patches)


def test_the_panel_holds_the_top_twelve(draw):
    ax = _panel(draw(_full_game(hitters=17)), 'hitting')
    assert len(_rows(ax)) == 12
    totals = [float(row[-1]) for row in _rows(ax)]
    assert totals == sorted(totals, reverse=True)


def test_one_base_is_the_same_length_in_both_panels(draw):
    for rates in (RATES, None):
        fig = draw(_full_game(), replacement_rates=rates)
        per_base = [np.diff(_panel(fig, name).transData.transform([(0, 0), (1, 0)]),
                            axis=0)[0][0] for name in ('hitting', 'pitching')]
        assert per_base[0] == pytest.approx(per_base[1])


# --- photos and logos ------------------------------------------------------

def _photo(height=213, width=213):
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    rgba[...] = (*PHOTO_BLUE, 255)
    return rgba


def test_passed_photos_are_used_and_nothing_is_loaded(draw):
    ids = {'Ace Starter': 1, 'Quick Out': 2, 'Sam Bat': 3}
    fig = draw(_duel(), replacement_rates=RATES, player_id_map=ids,
               player_photos={1: _photo(), 3: _photo(300, 200)})
    assert _marks(_panel(fig, 'pitching')) == {
        0: PHOTO_BLUE, 1: LOGO_RED, 2: LOGO_RED, 3: LOGO_RED}
    hitting = _panel(fig, 'hitting')
    assert _names(hitting)[0] == 'P. Bat'
    assert _marks(hitting) == {0: LOGO_RED, 1: PHOTO_BLUE}


@pytest.mark.parametrize('photos', [{}, {1: None}, {1: 'not a picture'}])
def test_a_row_without_a_usable_photo_shows_the_logo(draw, photos):
    fig = draw(_duel(), replacement_rates=RATES, player_photos=photos,
               player_id_map={'Ace Starter': 1})
    assert set(_marks(_panel(fig, 'pitching')).values()) == {LOGO_RED}


def test_photos_load_as_before_when_none_are_passed(draw, monkeypatch):
    asked = []

    def loader(player_id, size=80):
        asked.append(player_id)
        return _photo(size, size) if player_id == 1 else None

    monkeypatch.setattr(viz, '_load_headshot', loader)
    fig = draw(_duel(), player_id_map={'Ace Starter': 1, 'Quick Out': 2})
    assert set(asked) == {1, 2}
    marks = _marks(_panel(fig, 'pitching'))
    assert sorted(marks.values()) == sorted([PHOTO_BLUE] + [LOGO_RED] * 3)


def test_a_photo_is_its_middle_square_cut_to_a_circle():
    photo = _photo(100, 60)
    photo[:20], photo[-20:] = (9, 9, 9, 255), (9, 9, 9, 255)
    round_photo = viz._round_photo(photo)
    side = round_photo.shape[0]
    assert round_photo.shape == (side, side, 4)
    assert round_photo[0, 0, 3] == 0 and round_photo[-1, -1, 3] == 0
    assert tuple(round_photo[side // 2, side // 2]) == (*PHOTO_BLUE, 255)
    assert tuple(round_photo[1, side // 2, :3]) == PHOTO_BLUE     # not the cut rows


@pytest.mark.parametrize('shape', [(90, 90), (120, 60), (60, 120)])
def test_a_logo_keeps_its_shape_and_its_column(draw, logos, shape):
    logos.update({'Dodgers': shape, 'Giants': shape})
    ax = _panel(draw(_full_game(), replacement_rates=RATES), 'pitching')
    fig = ax.figure
    boxes = [_box(a.offsetbox) for a in ax.artists if isinstance(a, AnnotationBbox)]
    assert len(boxes) == 10
    first_name = min(_box(t).x0 for t in ax.texts)
    for box in boxes:
        assert box.width / box.height == pytest.approx(shape[1] / shape[0], rel=0.05)
        assert box.x1 < first_name
        assert box.x0 > viz._PLAYERS_LEFT * fig.dpi - 1
    for a, b in zip(boxes, boxes[1:]):
        assert not a.overlaps(b)


def test_a_logo_shrinks_smoothly(draw, monkeypatch):
    """Fine stripes average out to one tone. Drawn by skipping pixels they come
    back as bold stripes, which is what makes a small logo look ragged."""
    stripes = np.full((300, 300, 4), 255, dtype=np.uint8)
    stripes[::3, :, :3] = 0
    monkeypatch.setattr(viz, 'getImage', lambda *a, **k: OffsetImage(stripes))
    fig = draw(_full_game())
    fig.set_dpi(200)                             # what the save uses
    fig.canvas.draw()
    page = np.asarray(fig.canvas.buffer_rgba())[..., 0].astype(float)
    logo = next(a for a in _panel(fig, 'hitting').artists if isinstance(a, AnnotationBbox))
    x0, y0, x1, y1 = np.round(_box(logo.offsetbox).extents).astype(int)
    inside = page[len(page) - y1 + 5:len(page) - y0 - 5, x0 + 5:x1 - 5]
    assert inside.size > 2000
    assert inside.std() < 12


def test_a_logo_that_cannot_load_leaves_its_rows_bare(draw, logos):
    logos['Dodgers'] = None
    ax = _panel(draw(_duel(), replacement_rates=RATES), 'pitching')
    # The visitors pitch to the home hitters: rows 0 and 2 are the Dodgers'.
    assert set(_marks(ax)) == {1, 3}
    assert len(_rows(ax)) == 4


# --- names -----------------------------------------------------------------

@pytest.mark.parametrize('name, drawn', [
    ('Sam Bat', 'S. Bat'), ('Elly De La Cruz', 'E. De La Cruz'), ('Ichiro', 'Ichiro'),
    ('Christian Encarnacion-Strand', 'C. Encarnacion-Strand'),
    ('Simeon Woods Richardson', 'S. Woods Richardson'),
    # Too wide with its initial, and fits without it.
    ('Wolfgang Mountbatten-Windsor', 'Mountbatten-Windsor')])
def test_a_name_that_is_too_wide_loses_its_initial(name, drawn):
    style.apply_base_style()
    assert viz._row_name(name) == drawn


def test_a_surname_that_is_still_too_wide_is_cut():
    style.apply_base_style()
    cut = viz._row_name('Hubert Wolfeschlegelsteinhausenbergerdorff')
    assert cut.startswith('Wolfeschlegel') and cut.endswith('...')
    assert viz._line_ems(cut) * viz._PLAYERS_NAME_PT / 72 <= viz._PLAYERS_NAME_W


# --- the whole figure ------------------------------------------------------

def _long_names():
    """Twelve hitters and ten pitchers, all with names past the column."""
    game = _Game()
    for i in range(12):
        side = 'away' if i % 2 else 'home'
        game.add(side, f'Maximilian Wolfeschlegelsteinhausen-Bergerdorff{i}',
                 f'Bartholomew Featherstonehaugh-Cholmondeley{i % 10}',
                 balls=[4.0 - 0.3 * i, 0.4], walks=i % 3, outs=20 if i == 1 else 1)
    return game


GAMES = {'usual': _full_game, 'long names': _long_names, 'duel': _duel,
         'one side': lambda: _full_game(pitchers=1)}


@pytest.mark.parametrize('teams', [('Dodgers', 'Giants'), ALL_STARS])
@pytest.mark.parametrize('rates', [RATES, None])
@pytest.mark.parametrize('game', GAMES)
def test_the_text_on_the_image(draw, teams, rates, game):
    fig = draw(GAMES[game](), *teams, replacement_rates=rates)
    texts = _texts(fig)
    words = [t.get_text() for t in texts]
    for once in (HITTING, SAVED if rates else ALLOWED,
                 'Batted balls (estimated bases)',
                 'Walks and hit-by-pitches (1 base each)'):
        assert words.count(once) == 1, once
    # em dash, en dash, minus sign
    assert not re.search('[\u2014\u2013\u2212]', ' '.join(words))
    assert 'different scale' not in ' '.join(words)
    for text in texts:
        assert text.get_fontsize() >= 13 - 1e-6 or text.axes is not None and \
            text.axes.get_label() == 'title_strip', text.get_text()
    boxes = [(t.get_text(), _box(t)) for t in texts]
    for (name, box), (other, box_b) in itertools.combinations(boxes, 2):
        assert not box.overlaps(box_b), f'{name!r} overlaps {other!r}'


def _saved(draw, tmp_path, name, game, **kwargs):
    out = tmp_path / f'{name}.png'
    fig = draw(game, save=out, **kwargs)
    return plt.imread(out).shape[:2], fig


def test_the_image_is_one_size_for_every_game(draw, logos, tmp_path):
    logos.update({'Dodgers': (60, 120), 'Giants': (120, 60)})
    sizes = {name: _saved(draw, tmp_path, name, game, **kwargs)[0]
             for name, game, kwargs in (
                 ('three', _full_game(pitchers=3), {'replacement_rates': RATES}),
                 ('thirteen', _full_game(pitchers=13), {'replacement_rates': RATES}),
                 ('allowed', _full_game(pitchers=13), {}),
                 ('long', _long_names(), {'replacement_rates': RATES}),
                 ('stars', _duel(), {'replacement_rates': RATES,
                                     'away': ALL_STARS[0], 'home': ALL_STARS[1]}))}
    assert len(set(sizes.values())) == 1, sizes
    height, width = sizes['three']
    assert 1.0 <= height / width <= 1.2


def test_every_text_clears_the_phone_floor(draw, tmp_path):
    """At least 6 px tall when the saved image is shown 390 px wide."""
    (_, width), fig = _saved(draw, tmp_path, 'chart', _long_names(),
                             replacement_rates=RATES)
    for text in _texts(fig):
        assert text.get_fontsize() * 50 / 72 * 390 / width >= 6.0, text.get_text()


def test_the_header_is_told_the_saved_width(draw, monkeypatch, tmp_path):
    asked, header = {}, viz.draw_game_header
    monkeypatch.setattr(viz, 'draw_game_header',
                        lambda *a, **k: asked.update(k) or header(*a, **k))
    (_, width), _ = _saved(draw, tmp_path, 'chart', _full_game(),
                           replacement_rates=RATES)
    assert asked['width_in'] == pytest.approx(width / 50, abs=0.05)


def test_outcomes_without_pitchers_still_draw(draw):
    game = _Game().add('home', 'Sam Bat', balls=[1.5], walks=1)
    for rates in (RATES, None):
        fig = draw(game, replacement_rates=rates)
        assert [a.get_label() for a in fig.axes].count('pitching') == 0
        assert _names(_panel(fig, 'hitting')) == ['S. Bat']
        assert not any('Pitching' in word for word in _words(fig))
