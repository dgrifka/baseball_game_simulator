"""The two-row header shared by the three charts of one game.

Every size in ``draw_game_header`` is a share of the image's width, so the
band and its text look the same on a wide spray chart and a tall player chart.
The result line is chosen by one rule that does not look at the chart, so the
charts of one game always show the same line.

Text is measured in DejaVu Sans, which ships with matplotlib and is the widest
font in the style module's list. A machine that has one of the narrower fonts
installed then gets the same answers as one that does not.
"""

import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from Simulator import style  # noqa: E402
from Simulator import visualizations as viz  # noqa: E402
from Simulator.constants import team_colors  # noqa: E402

HANDLE, SITE = viz.WATERMARK_HANDLE, viz.WATERMARK_SITE
PCTS = {'away': '69', 'home': '17', 'tie': '15'}
FULL = 'Dodgers 4, Giants 3  (09/26/2026)    Deserved to win: 69% / 17%, tie 15%'
SHORT = 'LAD 4, SF 3  (09/26/2026)    Deserved to win: 69% / 17%, tie 15%'
CLUBS = ('Dodgers', 4, 'Giants', 3, '09/26/2026', PCTS)
ALL_STARS = ('American League All-Stars', 4, 'National League All-Stars', 0,
             '07/14/2026', {'away': '89', 'home': '3', 'tie': '8'})
TITLES = ('Who hit the ball better?', 'How many runs did each team deserve?',
          'Who contributed most?')


@pytest.fixture(autouse=True)
def dejavu_with_a_band(monkeypatch):
    """DejaVu Sans everywhere and a filled band; both restored afterwards."""
    monkeypatch.setattr(style, '_BODY_FONTS', ['DejaVu Sans'])
    monkeypatch.setattr(viz, 'getImage', lambda *a, **k: None)   # no logo downloads
    saved = dict(style.PALETTE)
    style.PALETTE.update(band='#123456', title_ink='#FFFFFF', stamp_ink='#FFFFFF')
    with matplotlib.rc_context({'font.family': ['DejaVu Sans']}):
        yield
    style.PALETTE.clear()
    style.PALETTE.update(saved)
    plt.close('all')


def _logo():
    rgba = np.zeros((100, 100, 4), dtype=np.uint8)
    rgba[..., 3] = 217
    return rgba


def _header(figsize, lines, title=TITLES[1], x=(0.05, 0.95), **kw):
    """A figure with the header over a plain filled body from x[0] to x[1]."""
    fig = plt.figure(figsize=figsize, dpi=150)
    bottom = style.draw_game_header(fig, title, lines, logo=_logo(),
                                    handle=HANDLE, site=SITE, **kw)
    ax = fig.add_axes([x[0], 0.05, x[1] - x[0], bottom - 0.10])
    ax.set_facecolor('#888888')
    ax.set_xticks([])
    ax.set_yticks([])
    return fig, bottom


def _line(fig):
    """The result line that was drawn."""
    found = [t for t in fig._dtw_strip.texts if 'Deserved to win' in t.get_text()]
    assert len(found) == 1
    return found[0]


def _assert_texts_clear(fig):
    """No two header texts (or the logo) touch, and none leaves the band."""
    renderer = fig.canvas.get_renderer()
    band = fig._dtw_band.get_window_extent(renderer)
    boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in fig._dtw_strip.texts]
    boxes += [('logo', a.get_window_extent(renderer)) for a in fig.axes
              if a.get_label() == 'watermark_logo']
    assert len(boxes) == 5
    for i, (name, box) in enumerate(boxes):
        assert box.x0 >= band.x0 and box.x1 <= band.x1, f"{name!r} leaves the band"
        assert box.y0 >= band.y0 and box.y1 <= band.y1, f"{name!r} leaves the band"
        for other, box_b in boxes[i + 1:]:
            assert not box.overlaps(box_b), f"{name!r} overlaps {other!r}"


@pytest.mark.parametrize('figsize, width_in', [
    ((12, 8.5), None), ((16, 9.5), None), ((14, 15.94), 13.1)])
def test_band_height_is_a_share_of_the_width(figsize, width_in):
    kw = {} if width_in is None else {'width_in': width_in}
    fig, bottom = _header(figsize, viz._result_lines(*CLUBS), **kw)
    height_in = fig._dtw_band.get_height() * figsize[1]
    assert height_in == pytest.approx(style.GAME_BAND_SHARE * (width_in or figsize[0]))
    assert bottom == pytest.approx(fig._dtw_band.get_y())
    assert fig._dtw_strip.get_label() == 'title_strip'


def test_the_band_follows_the_saved_width_and_keeps_its_bottom_edge(tmp_path):
    """The body reaches past the figure, so the saved image is wider than
    planned: the band grows upward with it, and its bottom edge stays put."""
    fig, bottom = _header((12, 8.5), viz._result_lines(*CLUBS), x=(-0.15, 1.0))
    x0, x1 = style.fit_band_to_content(fig)
    band = fig._dtw_band
    assert (x0, x1) == pytest.approx((-0.15, 1.0), abs=2e-3)
    assert band.get_y() == pytest.approx(bottom)
    out = tmp_path / 'wide.png'
    fig.savefig(out, dpi=100, bbox_inches='tight', pad_inches=0.1)
    saved_in = plt.imread(out).shape[1] / 100
    assert band.get_height() * 8.5 / saved_in == pytest.approx(style.GAME_BAND_SHARE, rel=0.01)


def test_band_stops_at_the_ink_not_at_the_axes_box():
    """An axes with nothing drawn near its edges does not stretch the band."""
    fig = plt.figure(figsize=(12, 8.5), dpi=150)
    bottom = style.draw_game_header(fig, TITLES[0], viz._result_lines(*CLUBS),
                                    logo=_logo(), handle=HANDLE, site=SITE)
    ax = fig.add_axes([0, 0, 1, bottom])
    ax.set_xlim(0, 1)
    ax.axis('off')
    ax.fill_between([0.08, 0.93], 0, 1, color='#888888')
    assert style.fit_band_to_content(fig) == pytest.approx((0.08, 0.93), abs=2e-3)


@pytest.mark.parametrize('figsize', [(12, 8.5), (16, 9.5)])
@pytest.mark.parametrize('game, drawn', [(ALL_STARS, 1), (CLUBS, 0)])
def test_the_line_fits_and_nothing_overlaps(figsize, game, drawn, capsys):
    lines = viz._result_lines(*game)
    fig, _ = _header(figsize, lines)
    style.fit_band_to_content(fig)
    assert _line(fig).get_text() == lines[drawn]
    _assert_texts_clear(fig)
    assert 'Warning' not in capsys.readouterr().out


@pytest.mark.parametrize('game', [ALL_STARS, CLUBS])
def test_the_same_lines_give_the_same_choice_on_every_figure(game):
    lines = viz._result_lines(*game)
    drawn = {_line(_header(size, lines)[0]).get_text()
             for size in ((12, 8.5), (16, 9.5), (14, 15.94))}
    assert len(drawn) == 1


def test_a_line_at_the_limit_clears_the_site_on_the_narrowest_chart(capsys):
    """The spray chart at Fenway Park, whose foul lines are the shortest: its
    ink spans 330 of the 390 px the saved image is shown at. A line exactly at
    the limit still leaves one line height before the site."""
    line = 'Deserved to win '
    while style._line_ems(line + 'i') <= style.RESULT_LINE_MAX_EMS:
        line += 'i'
    fig, _ = _header((16, 9.5), [line, 'short'], title=TITLES[0], x=(0.0843, 0.9157))
    # Keep the saved width at the spray chart's, wider than the ink.
    blank = fig.add_axes([0.015, 0.05, 0.97, 0.5], zorder=-5)
    blank.axis('off')
    style.fit_band_to_content(fig)
    assert _line(fig).get_text() == line
    assert 'does not fit' not in capsys.readouterr().out
    _assert_texts_clear(fig)


def test_the_logo_is_not_clipped_to_its_axes():
    """The axes edge falls between pixels. Clipping there shaves the top row
    off a round logo, which then looks flat on top."""
    fig, _ = _header((16, 9.5), viz._result_lines(*CLUBS))
    images = [im for a in fig.axes if a.get_label() == 'watermark_logo'
              for im in a.images]
    assert len(images) == 1
    assert not images[0].get_clip_on()


def test_a_line_that_cannot_fit_prints_a_warning(capsys):
    fig, _ = _header((12, 8.5), ['Deserved to win ' + 'x' * 80])
    style.fit_band_to_content(fig)
    assert 'Warning: game header result line does not fit' in capsys.readouterr().out


def test_result_lines_literals():
    assert viz._result_lines(*CLUBS) == [FULL, SHORT]


def test_every_team_has_a_short_name():
    assert set(viz.SHORT_NAMES) == set(team_colors)
    assert len(set(viz.SHORT_NAMES.values())) == len(viz.SHORT_NAMES)
    assert viz._result_lines('Japan', 3, 'Italy', 2, '03/10/2026', PCTS)[1].startswith(
        'Japan 3, Italy 2')


def test_run_dist_header(monkeypatch, tmp_path):
    captured = {}

    def fake_finalize(fig, filepath, **kwargs):
        style.fit_band_to_content(fig)
        captured['fig'] = fig
        captured['texts'] = [t.get_text() for t in fig.findobj(matplotlib.text.Text)]
        captured['strip'] = [t.get_text() for t in fig._dtw_strip.texts]
        _assert_texts_clear(fig)

    monkeypatch.setattr(viz, 'finalize', fake_finalize)
    viz.run_dist(4, np.array([1, 2, 3, 3]), np.array([2, 4, 4, 5]), 'Giants', 'Dodgers',
                 3, 4, 17.0, 69.0, 15.0, '09/26/2026', images_dir=str(tmp_path))
    assert 'How many runs did each team deserve?' in captured['strip']
    assert FULL in captured['strip']
    assert not [t for t in captured['texts'] if 'Most Likely' in t or 'DTW' in t]
    # em dash, en dash, minus sign
    assert not re.search('[\u2014\u2013\u2212]', ' '.join(captured['strip']))


def test_the_default_palette_draws_no_band(tmp_path):
    style.PALETTE.update(band=None, title_ink=None, stamp_ink=None)
    fig, _ = _header((12, 8.5), viz._result_lines(*CLUBS))
    assert fig.patches == []
    style.finalize(fig, str(tmp_path / 'cream.png'), dpi=50)
    corner = plt.imread(tmp_path / 'cream.png')[2, 2, :3]
    assert (np.round(corner * 255) == (0xFC, 0xFA, 0xF6)).all()


def test_the_older_strip_is_unchanged():
    """title_axes + draw_title_block draw what they drew before this header
    existed. The numbers were read off that version of the code."""
    fig = plt.figure(figsize=(12, 8.5))
    ax = fig.add_axes([0.08, 0.10, 0.88, 0.70])
    ax.plot([0, 1], [0, 1])
    strip = style.title_axes(fig, height_frac=0.13, top_pad=0.02)
    logo = np.zeros((100, 200, 4), dtype=np.uint8)
    style.draw_title_block(strip, 'A plain title', ['Row one', 'Row two'],
                           title_size=20, subtitle_size=11, logo=logo,
                           handle='Data: MLB', site='site.com')
    band = fig._dtw_band
    texts = {t.get_text(): (*t.get_position(), t.get_fontsize()) for t in strip.texts}
    lax = [a for a in fig.axes if a.get_label() == 'watermark_logo'][0]

    assert (band.get_x(), band.get_y(), band.get_width(), band.get_height()) == \
        pytest.approx((0, 0.85, 1, 0.15))
    assert strip.get_position().bounds == pytest.approx((0.04, 0.85, 0.84, 0.13))
    assert lax.get_position().bounds == pytest.approx(
        (0.813796, 0.926846, 0.066204, 0.046732), abs=1e-6)
    want = {'A plain title': (0.0, 0.906611, 20), 'Data: MLB': (1.0, 0.466692, 11),
            'site.com': (1.0, 0.259301, 11), 'Row one': (0.0, 0.466692, 11),
            'Row two': (0.0, 0.259301, 11)}
    assert set(texts) == set(want)
    for name, values in want.items():
        assert texts[name] == pytest.approx(values, abs=1e-6), name

    style.fit_band_to_content(fig)
    assert (band.get_x(), band.get_width()) == pytest.approx((0.053565, 0.906435), abs=1e-3)
    assert strip.get_position().bounds == pytest.approx(
        (0.078565, 0.85, 0.856435, 0.13), abs=1e-3)
