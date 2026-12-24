import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.ticker as ticker
from matplotlib.patches import Rectangle
import matplotlib.patches as patches
from matplotlib.patches import Polygon
from scipy.interpolate import griddata
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox, blended_transform_factory
import matplotlib.colors as colors
import pandas as pd
import numpy as np
import joblib

from Simulator.constants import (
    team_colors, mlb_team_logos,
    STADIUM_DIMENSIONS, DEFAULT_STADIUM_DIMENSIONS, FEET_TO_PLOT,
    TEAM_LOGO_MAP, TEAM_DISPLAY_MAP
)
from Simulator.game_simulator import prepare_batted_ball_features
from Simulator.style import (
    PALETTE, apply_base_style, get_team_color, lighten, darken,
    stamp_header, title_axes, draw_title_block, draw_game_header, finalize,
    heading_font, place_mark, _line_ems, GAME_BAND_SHARE,
)
from matplotlib.offsetbox import (
    AnnotationBbox, DrawingArea, HPacker, OffsetImage, TextArea, VPacker,
)
from matplotlib.path import Path
from matplotlib.patheffects import withStroke
import requests
from io import BytesIO
from PIL import Image, ImageEnhance
import functools
import os
from numbers import Real

# Resolve paths relative to the repo root (parent of Simulator/)
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODEL_PATH = os.path.join(_REPO_ROOT, 'Model', 'batted_ball_model.pkl')
_CONTOUR_PATH = os.path.join(_REPO_ROOT, 'Data', 'contour_data.csv')
_LOGO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'assets', 'mlb_simulator_logo.png')

# The watermark's attribution line. One constant so the string drawn in the
# title strip and the one the retired chart pastes can never drift apart.
WATERMARK_HANDLE = 'Data: MLB  |  @mlb_simulator'
# The site line drawn under the handle on the four social charts.
WATERMARK_SITE = 'dtwbaseball.com'

# Lazy-loaded caches
_contour_cache = None
_model_cache = None

# ---------------------------------------------------------------------------
# Spray-angle vertex (rendering only)
# ---------------------------------------------------------------------------
# The published hit-coordinate origin used by the model feature pipeline
# (Model.feature_engineering.HOME_PLATE_X/Y) was fitted so that coordinate
# *distance* reconciles with Statcast's reported distance. It is not the angular
# vertex: measured from it, ~5% of home runs come out beyond 45 degrees of raw
# spray, i.e. landing foul, which is impossible by rule. Moving the vertex to
# (127.4, 215.0) drops that to ~0.2% while leaving the distance reconciliation
# intact, so it is what the charts draw from.
VERTEX_CALIBRATED_X = 127.4
VERTEX_CALIBRATED_Y = 215.0


def calculate_spray_angle_calibrated(coord_x, coord_y):
    """Spray angle in degrees from the calibrated *rendering* vertex.

    Rendering/display convention only. The model feature pipeline intentionally
    keeps the frozen legacy vertex (Model.feature_engineering.HOME_PLATE_X/Y),
    because every shipped model was trained on angles measured from it; nothing
    under Model/ may import this function. Calibration evidence: with the frozen
    vertex ~4.9% of 2024 home runs plot outside the foul lines, which cannot
    happen in a real game; with this vertex the rate falls to ~0.2%.

    Args:
        coord_x (float): hitData.coordinates.coordX from MLB API
        coord_y (float): hitData.coordinates.coordY from MLB API

    Returns:
        float: Spray angle in degrees. 0 = straight to center field,
            negative = toward left field, positive = toward right field.
    """
    delta_x = coord_x - VERTEX_CALIBRATED_X
    delta_y = VERTEX_CALIBRATED_Y - coord_y  # Y decreases into the outfield

    return np.degrees(np.arctan2(delta_x, delta_y))


def _get_contour_data():
    """Load and cache contour data for la_ev_graph."""
    global _contour_cache
    if _contour_cache is None:
        _contour_cache = pd.read_csv(_CONTOUR_PATH).dropna()
    return _contour_cache


def _get_model():
    """Load and cache the batted ball model."""
    global _model_cache
    if _model_cache is None:
        _model_cache = joblib.load(_MODEL_PATH)
    return _model_cache


# ---------------------------------------------------------------------------
# Player headshot helpers
# ---------------------------------------------------------------------------
_HEADSHOT_CACHE_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", ".headshot_cache"
)
_headshot_mem_cache = {}


def _load_headshot(player_id, size=80):
    """Download, circular-crop, and cache a player headshot. Returns np.ndarray or None."""
    if player_id in _headshot_mem_cache:
        return _headshot_mem_cache[player_id]

    if player_id is None:
        _headshot_mem_cache[player_id] = None
        return None

    try:
        pid = int(player_id)
    except (ValueError, TypeError):
        _headshot_mem_cache[player_id] = None
        return None

    os.makedirs(_HEADSHOT_CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(_HEADSHOT_CACHE_DIR, f"{pid}.png")

    try:
        if os.path.exists(cache_path):
            img = Image.open(cache_path).convert("RGBA")
        else:
            url = (
                f"https://img.mlbstatic.com/mlb-photos/image/upload/"
                f"d_people:generic:headshot:silo:current.png/"
                f"w_213,q_auto:best/v1/people/{pid}/headshot/silo/current.png"
            )
            resp = requests.get(url, timeout=10)
            resp.raise_for_status()
            img = Image.open(BytesIO(resp.content)).convert("RGBA")
            img.save(cache_path)

        img = img.resize((size, size), Image.Resampling.LANCZOS)
        mask = Image.new("L", (size, size), 0)
        from PIL import ImageDraw as _ImageDraw
        _ImageDraw.Draw(mask).ellipse((0, 0, size - 1, size - 1), fill=255)
        r, g, b, a = img.split()
        img = Image.merge("RGBA", (r, g, b, mask))
        data = np.array(img)
        _headshot_mem_cache[player_id] = data
        return data
    except Exception:
        _headshot_mem_cache[player_id] = None
        return None


def _disc(logo, pad=0.10):
    """Composite ``logo`` (RGBA PIL image) centred on an opaque white disc.

    The disc's side is ``max(w, h) * (1 + 2 * pad)``. Drawn at 4x and
    downsampled so its edge is antialiased.
    """
    w, h = logo.size
    side = int(round(max(w, h) * (1 + 2 * pad)))
    big = Image.new('L', (side * 4, side * 4), 0)
    from PIL import ImageDraw as _ImageDraw
    _ImageDraw.Draw(big).ellipse((0, 0, side * 4 - 1, side * 4 - 1), fill=255)
    out = Image.new('RGBA', (side, side), (255, 255, 255, 0))
    out.putalpha(big.resize((side, side), Image.LANCZOS))
    out.alpha_composite(logo, ((side - w) // 2, (side - h) // 2))
    return out


def _stamp_disc():
    """Whether the stamp logo goes on a white disc — read at call time."""
    return bool(PALETTE.get('stamp_disc'))


def _watermark_logo_native():
    """The watermark logo as a keyed RGBA PIL image at its native size."""
    return _watermark_logo_native_for(_stamp_disc())


@functools.lru_cache(maxsize=2)
def _watermark_logo_native_for(disc):
    """Cached body of ``_watermark_logo_native``, keyed on the disc flag.

    The shipped asset is already RGBA with its white background keyed out, so
    the white-mask branch only runs for a legacy RGB asset. The 0.85 alpha
    multiply stays here rather than baked into the file, so the rendered
    watermark is identical either way. The disc, when on, goes under the logo
    BEFORE that multiply so disc and logo fade together.
    """
    logo = Image.open(_LOGO_PATH)
    if logo.mode != 'RGBA':
        logo = logo.convert('RGBA')
        logo_data = np.array(logo)
        r, g, b = logo_data[:, :, 0], logo_data[:, :, 1], logo_data[:, :, 2]
        white_mask = (r > 240) & (g > 240) & (b > 240)
        logo_data[white_mask, 3] = 0
        logo = Image.fromarray(logo_data)

    if disc:
        logo = _disc(logo)

    logo_data = np.array(logo)
    logo_data[:, :, 3] = (logo_data[:, :, 3].astype(float) * 0.85).astype(np.uint8)
    return Image.fromarray(logo_data)


def _watermark_logo_rgba():
    """The keyed watermark logo as an RGBA array at native size.

    For the matplotlib title-strip watermark, which sizes the logo itself via
    the axes it is drawn into — so this must not resize. Deliberately kept
    separate from ``_watermark_logo``, whose whole job is to rasterize to a
    pixel height for the PIL paste.
    """
    return _watermark_logo_rgba_for(_stamp_disc())


@functools.lru_cache(maxsize=2)
def _watermark_logo_rgba_for(disc):
    return np.asarray(_watermark_logo_native_for(disc))


def _watermark_logo(target_h):
    """Return the watermark logo as RGBA, pre-keyed and scaled to ``target_h``."""
    return _watermark_logo_for(target_h, _stamp_disc())


@functools.lru_cache(maxsize=16)
def _watermark_logo_for(target_h, disc):
    """Memoized per (target height, disc): a process renders many charts at
    the same image size, and this used to decode + white-key + alpha-scale the
    full asset on every single save.
    """
    logo = _watermark_logo_native_for(disc)
    logo_w = int(target_h * logo.width / logo.height)
    return logo.resize((logo_w, target_h), Image.LANCZOS)


def _apply_watermark(filepath, position='top-right', y_pct=None):
    """Add logo + watermark text to a saved image file using PIL.

    Positions the logo and text at a fixed percentage offset from the
    specified corner of the saved image.  This is immune to matplotlib
    figure-size, DPI, and bbox_inches='tight' differences.

    Parameters
    ----------
    filepath : str
        Path to the saved image file (modified in place).
    position : str
        'top-right' or 'top-left'.
    y_pct : float, optional
        Vertical position as fraction of image height (0.0 = top, 1.0 = bottom).
        The logo top edge is placed at this position. Default ~1.2% from top.
    """
    from PIL import ImageDraw, ImageFont
    import matplotlib.font_manager as fm

    try:
        img = Image.open(filepath).convert('RGBA')
        w, h = img.size

        # Scale logo relative to the smaller dimension (avoids overflow on narrow images)
        ref = min(w, h)
        logo_h = max(20, int(ref * 0.045))
        logo = _watermark_logo(logo_h)
        logo_w = logo.width

        # Prepare text — sized so it's slightly wider than the logo
        text = WATERMARK_HANDLE
        font_size = max(10, int(ref * 0.014))
        try:
            font_path = fm.findfont(fm.FontProperties(family='DejaVu Sans'))
            font = ImageFont.truetype(font_path, font_size)
        except Exception:
            font = ImageFont.load_default()

        tmp_draw = ImageDraw.Draw(img)
        text_bbox = tmp_draw.textbbox((0, 0), text, font=font)
        text_w = text_bbox[2] - text_bbox[0]
        text_h = text_bbox[3] - text_bbox[1]

        # Position
        margin = int(w * 0.02)
        gap = int(ref * 0.003)

        block_w = max(logo_w, text_w)

        if position == 'top-left':
            center_x = margin + block_w // 2
        else:
            center_x = w - margin - block_w // 2

        logo_y = int(h * y_pct) if y_pct is not None else int(h * 0.012)
        logo_x = center_x - logo_w // 2
        text_x = center_x - text_w // 2
        text_y = logo_y + logo_h + gap

        img.paste(logo, (logo_x, logo_y), logo)
        draw = ImageDraw.Draw(img)
        ink = PALETTE.get('stamp_ink')
        fill = tuple(int(round(c * 255)) for c in to_rgb(ink)) if ink else (140, 140, 140)
        draw.text((text_x, text_y), text, fill=fill, font=font)

        img.convert('RGB').save(filepath)
    except Exception as e:
        print(f"Warning: could not apply watermark to {filepath}: {e}")


def _pcts(away, home, tie=None):
    """Format deserve-to-win percentages once, for labels and filenames.

    Every chart formatted these with the same ``f"{v:.0f}"`` inline. Keeping
    it in one place is what guarantees the number in a chart's subtitle and
    the number in its filename can never drift apart.
    """
    out = {'away': f"{away:.0f}", 'home': f"{home:.0f}"}
    if tie is not None:
        out['tie'] = f"{tie:.0f}"
    return out


def _relative_luminance(color):
    """WCAG relative luminance of ``color`` (sRGB, 0..1)."""
    def _lin(v):
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = (_lin(c) for c in to_rgb(color))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast_text(bg_color):
    """Pick white or the dark ink color for text drawn on ``bg_color``.

    Returns whichever gives the higher WCAG contrast ratio, rather than
    comparing luminance to a hand-picked cutoff. Every lightened team color
    used for walk segments lands in the 0.59-0.77 luminance band, where white
    scores 1.8:1-2.9:1 (below the 3:1 floor for large text) and the dark ink
    scores 6:1-10:1, so any single cutoff in that band gets some teams wrong.
    """
    bg = _relative_luminance(bg_color)

    def _ratio(fg):
        hi, lo = sorted((bg, _relative_luminance(fg)), reverse=True)
        return (hi + 0.05) / (lo + 0.05)

    return 'white' if _ratio('white') > _ratio(PALETTE['text']) else PALETTE['text']


# MLB's own club abbreviations, for a header line that is too long with the
# full names. One entry per key of team_colors.
SHORT_NAMES = {
    'D-backs': 'ARI', 'Braves': 'ATL', 'Orioles': 'BAL', 'Red Sox': 'BOS',
    'Cubs': 'CHC', 'White Sox': 'CWS', 'Reds': 'CIN', 'Guardians': 'CLE',
    'Rockies': 'COL', 'Tigers': 'DET', 'Astros': 'HOU', 'Royals': 'KC',
    'Angels': 'LAA', 'Dodgers': 'LAD', 'Marlins': 'MIA', 'Brewers': 'MIL',
    'Twins': 'MIN', 'Mets': 'NYM', 'Yankees': 'NYY', 'Athletics': 'ATH',
    'Phillies': 'PHI', 'Pirates': 'PIT', 'Padres': 'SD', 'Giants': 'SF',
    'Mariners': 'SEA', 'Cardinals': 'STL', 'Rays': 'TB', 'Rangers': 'TEX',
    'Blue Jays': 'TOR', 'Nationals': 'WSH',
    'American League All-Stars': 'AL', 'National League All-Stars': 'NL',
}


def _result_lines(away_name, away_score, home_name, home_score,
                  formatted_date, pcts):
    """The game header's result line: ``[full names, short names]``.

    The percentages follow the order of the score. A name with no short form
    keeps its full name.
    """
    def line(away, home):
        return (f"{away} {away_score}, {home} {home_score}  ({formatted_date})"
                f"    Deserved to win: {pcts['away']}% / {pcts['home']}%, "
                f"tie {pcts['tie']}%")
    return [line(away_name, home_name),
            line(SHORT_NAMES.get(away_name, away_name),
                 SHORT_NAMES.get(home_name, home_name))]


def _out_path(images_dir, away_name, home_name, away_score, home_score,
              pcts, suffix):
    """Build (and ensure the directory for) a chart's output path.

    Filenames are consumed downstream, so the shape here is deliberately
    byte-identical to the five inline f-strings it replaces.
    """
    os.makedirs(images_dir, exist_ok=True)
    filename = (f"{away_name}_{home_name}_{away_score}-{home_score}"
                f"--{pcts['away']}-{pcts['home']}_{suffix}.png")
    return os.path.join(images_dir, filename)


_NAME_SUFFIXES = {'jr', 'jr.', 'sr', 'sr.', 'ii', 'iii', 'iv'}


def surname(full_name):
    """Return the surname portion of a full player name, for chart labels.

    Drops the first token (the given name) and any trailing generational
    suffix, keeping multi-token surnames intact:

        "Vladimir Guerrero Jr." -> "Guerrero"
        "Elly De La Cruz"       -> "De La Cruz"
        "Cal Raleigh"           -> "Raleigh"
        "Ichiro"                -> "Ichiro"

    A single-token name is returned unchanged; an empty/None name yields ''.
    """
    parts = (full_name or '').split()
    while len(parts) > 1 and parts[-1].lower() in _NAME_SUFFIXES:
        parts.pop()
    if len(parts) > 1:
        return ' '.join(parts[1:])
    return parts[0] if parts else ''


def get_team_logo(team_name, mlb_team_logos, logo_cache={}):
    """
    Retrieves team logo URL with caching.
    
    Args:
        team_name (str): MLB team name
        mlb_team_logos (list): List of team logo URL dictionaries
        logo_cache (dict): Cache for logo URLs
        
    Returns:
        str: Logo URL or None if not found
    """
    if team_name in logo_cache:
        return logo_cache[team_name]
        
    logo_url = next((team['logo_url'] for team in mlb_team_logos 
                    if team['team'] == team_name), None)
    if logo_url:
        logo_cache[team_name] = logo_url
    else:
        print(f"Logo not found for {team_name}")
    return logo_url

def getImage(path, zoom=0.5, size=(50, 50), alpha=0.6, image_cache={}):
    """
    Processes team logo image with caching of raw image data.
    
    Args:
        path (str): Image URL
        zoom (float): Image zoom level
        size (tuple): Target image size
        alpha (float): Transparency level
        image_cache (dict): Cache for processed image data
        
    Returns:
        OffsetImage: Fresh OffsetImage instance for each call
    """
    # Cache key includes size and alpha: the processed pixel data depends on
    # both, so keying on path alone made a logo's size/opacity depend on which
    # chart happened to render first in the process.
    cache_key = (path, tuple(size), alpha)
    try:
        # Cache the processed image data, not the OffsetImage
        if cache_key not in image_cache:
            img = Image.open(BytesIO(requests.get(path).content))
            img = img.resize(size, Image.LANCZOS).convert("RGBA")
            
            # Enhance and crop
            img = ImageEnhance.Sharpness(img).enhance(2.5)
            data = np.array(img)
            mask = data[:, :, 3] > 0
            ymin, ymax = np.where(np.any(mask, axis=1))[0][[0, -1]]
            xmin, xmax = np.where(np.any(mask, axis=0))[0][[0, -1]]
            
            # Create transparent background
            new_img = Image.new('RGBA', size, (255, 255, 255, 0))
            cropped = img.crop((xmin, ymin, xmax+1, ymax+1))
            paste_pos = tuple((s - c) // 2 for s, c in zip(size, cropped.size))
            new_img.paste(cropped, paste_pos, cropped)
            
            # Apply alpha and store the processed data
            data = np.array(new_img)
            data[:, :, 3] = (data[:, :, 3] * alpha).astype(np.uint8)
            image_cache[cache_key] = data

        # Create a fresh OffsetImage instance for each call
        return OffsetImage(Image.fromarray(image_cache[cache_key].copy()), zoom=zoom)
    
    except Exception as e:
        print(f"Error loading image from {path}: {str(e)}")
        return None
        
def la_ev_graph(home_outcomes, away_outcomes, away_estimated_total_bases, home_estimated_total_bases, 
                home_team, away_team, home_score, away_score, home_win_percentage, away_win_percentage, 
                tie_percentage, mlb_team_logos, formatted_date, images_dir="images"):
    """
    Creates enhanced launch angle vs exit velocity visualization with team performance overlay.
    """
    # NB: this used to switch to the seaborn whitegrid style globally and call
    # plt.close('all'), which reset rcParams process-wide and leaked a white grid
    # into every chart rendered afterwards. Use the shared cream style instead.
    apply_base_style()

    percentages = _pcts(away_win_percentage, home_win_percentage, tie_percentage)

    # Extract data
    outcomes = {
        'home': {'ev': [], 'la': [], 'walks': home_outcomes.count('walk'), 
                'stolen_base': home_outcomes.count('stolen_base')},
        'away': {'ev': [], 'la': [], 'walks': away_outcomes.count('walk'),
                'stolen_base': away_outcomes.count('stolen_base')}
    }
    
    # At the beginning of your function, filter out data points below your x-axis limit:
    for team, team_outcomes in [('home', home_outcomes), ('away', away_outcomes)]:
        temp_ev = [o[0] for o in team_outcomes if isinstance(o, list)]
        temp_la = [o[1] for o in team_outcomes if isinstance(o, list)]
        # Filter points within axis limits
        filtered_indices = [i for i, ev in enumerate(temp_ev) if 55 <= ev <= 120]
        outcomes[team]['ev'] = [temp_ev[i] for i in filtered_indices]
        outcomes[team]['la'] = [temp_la[i] for i in filtered_indices]
        
    # Create figure with higher DPI for sharper rendering. Add constrained_layout instead of tight bbox_inches
    fig = plt.figure(figsize=(12, 8), dpi=150, constrained_layout=True)
    try:
        fig.patch.set_facecolor(PALETTE['bg'])

        # Load and process contour data with improved interpolation
        contour_data = _get_contour_data()
        x, y, z = contour_data['x'].values, contour_data['y'].values, contour_data['z'].values

        xi = np.linspace(x.min(), x.max(), 200)  # Increased resolution
        yi = np.linspace(y.min(), y.max(), 200)
        X, Y = np.meshgrid(xi, yi)
        Z = griddata((x, y), z, (X, Y), method='cubic', fill_value=0)

        # Grayscale colormap
        colors_list = ["white", "#E6E6E6", "#CCCCCC", "#B3B3B3", "#999999", "#808080", "#666666", "#4A4A4A"]
        levels = [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4]
        cmap = colors.LinearSegmentedColormap.from_list("custom", colors_list, N=256)

        # Plot contours with improved aesthetics
        Z = np.clip(Z, 0.5, 4)
        contour = plt.contourf(X, Y, Z, levels=levels, cmap=cmap, alpha=0.8)
        plt.contour(X, Y, Z, levels=levels, colors='gray', linewidths=0.3, alpha=0.3)
        plt.gca().set_facecolor(PALETTE['bg'])

        # Enhanced colorbar
        cbar = plt.colorbar(contour, label='Average Total Bases')
        cbar.ax.tick_params(labelsize=12)
        cbar.set_label('Average Total Bases', size=14, labelpad=15)

        # Plot team data with improved visibility
        for team, data in outcomes.items():
            team_name = home_team if team == 'home' else away_team
            logo_url = get_team_logo(team_name, mlb_team_logos)

            if logo_url:
                for x, y in zip(data['ev'], data['la']):
                    img = getImage(logo_url, zoom=0.65 if team == 'home' else 0.635,
                                 alpha=0.8 if team == 'home' else 0.785)
                    if img:
                        ab = AnnotationBbox(img, (x, y), frameon=False)
                        plt.gca().add_artist(ab)

        # Enhanced formatting
        plt.axhline(y=0, color='black', alpha=0.6, linewidth=1.0, linestyle='--')

        # Walks/HBP/SB section with improved typography
        plt.text(0.05, 0.95, 'Walks/HBP/SB', transform=plt.gca().transAxes,
                 fontsize=16, fontweight='bold', verticalalignment='top')
        plt.text(0.05, 0.90, f'{away_team}: {outcomes["away"]["walks"] + outcomes["away"]["stolen_base"]}',
                 transform=plt.gca().transAxes, fontsize=14, verticalalignment='top')
        plt.text(0.05, 0.85, f'{home_team}: {outcomes["home"]["walks"] + outcomes["home"]["stolen_base"]}',
                 transform=plt.gca().transAxes, fontsize=14, verticalalignment='top')

        # Watermark (applied after save via _apply_watermark below)

        # Improved labels and title
        plt.xlabel('Exit Velocity (mph)', fontsize=16, labelpad=12)
        plt.ylabel('Launch Angle', fontsize=16, labelpad=12)

        title = f'Batted Ball Exit Velo / Launch Angle by Team\n' \
                f'Actual Score:     {away_team} {str(away_score)} - {home_team} {str(home_score)}  ({formatted_date})\n' \
                f'Deserve-to-Win: {away_team} {percentages["away"]}%, {home_team} ' \
                f'{percentages["home"]}%, Tie {percentages["tie"]}%'

        plt.title(title, fontsize=16, loc='left', pad=15, fontweight='bold')

        # Enhanced tick formatting
        plt.xticks(fontsize=14)
        plt.yticks(fontsize=14)
        plt.gca().yaxis.set_major_formatter(ticker.FormatStrFormatter('%d°'))

        # Clean up spines
        for spine in ['top', 'right']:
            plt.gca().spines[spine].set_visible(False)

        # Set axis limits with padding
        plt.xlim(55, 120)
        plt.ylim(-70, 70)

        # Save with high quality — same filename as before.
        filepath = _out_path(images_dir, away_team, home_team,
                             away_score, home_score, percentages, 'bb')
        finalize(fig, filepath, dpi=200, apply_watermark_fn=_apply_watermark)
    finally:
        plt.close(fig)


# The run chart's bars: 0 to 9 runs, then one bar for 10 or more.
_RUN_LABELS = [*map(str, range(10)), '10+']
_BAR_WIDTH = 0.82            # of the space between two run totals
_STUB = 0.5                  # height of the solid bar for "under 1"
_ROW_NAME_MAX_IN = 1.85      # widest team name beside a row
_ROW_LOGO_IN = 0.80          # height of the logo above it


def _run_counts(runs):
    """How many simulated games ended on 0, 1, ... 9 runs, then 10 or more."""
    last = len(_RUN_LABELS) - 1
    slots = np.minimum(np.asarray(runs).astype(int), last)
    return np.bincount(slots, minlength=last + 1)


def _games_of_100(runs):
    """``_run_counts`` as 11 whole numbers that add up to 100.

    Every share is rounded down, then the units left over go one each to the
    shares that lost the largest fraction. The lower run total wins a tie.
    """
    counts = _run_counts(runs)
    games, lost = np.divmod(counts * 100, counts.sum())
    largest_first = np.argsort(-lost, kind='stable')
    games[largest_first[:100 - games.sum()]] += 1
    return games.tolist()


def _row_logo(team):
    """A team's logo with its blank margin cropped off, or None without one."""
    url = get_team_logo(team, mlb_team_logos)
    image = getImage(url, size=(300, 300), alpha=1.0) if url else None
    if image is None:
        return None
    rgba = np.asarray(image.get_data())
    rows, cols = np.nonzero(rgba[..., 3])
    return rgba[rows.min():rows.max() + 1, cols.min():cols.max() + 1]


def _draw_row_label(ax, team, score, x):
    """The team's logo, name and actual score, stacked left of its row of bars.

    ``x`` is the stack's left edge in inches. The stack is centered on the
    row, with or without a logo. A name wider than ``_ROW_NAME_MAX_IN`` goes
    on two lines, and one that is still too wide uses its short form.
    """
    fig = ax.figure
    fig_w, fig_h = fig.get_size_inches()

    def put(text, **font):
        return ax.text(x / fig_w, 0, text, transform=fig.transFigure,
                       ha='left', va='bottom', color=PALETTE['text'], **font)

    def size_in(text):
        box = text.get_window_extent(fig.canvas.get_renderer())
        return box.width / fig.dpi, box.height / fig.dpi

    label = put(team, fontsize=22, fontweight='bold', linespacing=1.0)

    def width_in(name):
        label.set_text(name)
        return size_in(label)[0]

    name = team
    if width_in(name) > _ROW_NAME_MAX_IN and ' ' in name:
        words = name.split(' ')
        wrapped = min((' '.join(words[:i]) + '\n' + ' '.join(words[i:])
                       for i in range(1, len(words))), key=width_in)
        name = (wrapped if width_in(wrapped) <= _ROW_NAME_MAX_IN
                else SHORT_NAMES.get(name, wrapped))
    label.set_text(name)
    score = int(score)
    actual = put(f"Actual: {score} run{'' if score == 1 else 's'}", fontsize=15)
    logo = _row_logo(team)

    actual_h, name_h = size_in(actual)[1], size_in(label)[1]
    text_gap, logo_gap = 0.07, 0.14
    stack_h = actual_h + text_gap + name_h
    if logo is not None:
        stack_h += logo_gap + _ROW_LOGO_IN
    row = ax.get_position()
    y = (row.y0 + row.y1) / 2 * fig_h - stack_h / 2
    actual.set_y(y / fig_h)
    y += actual_h + text_gap
    label.set_y(y / fig_h)
    if logo is not None:
        y += name_h + logo_gap + _ROW_LOGO_IN / 2
        half_w = _ROW_LOGO_IN * logo.shape[1] / logo.shape[0] / 2
        # No disc: it would reach left of the name and widen the saved image.
        place_mark(ax, logo, ((x + half_w) / fig_w, y / fig_h),
                   _ROW_LOGO_IN * fig.dpi, disc=False, xycoords=fig.transFigure)


def _draw_count(ax, slot, height, number, bar_color):
    """Write ``number`` over "of 100" inside the solid bar, or just above it.

    The two lines go inside when they fit with a small margin. ``height`` is
    the bar's height, and the row's limits must already be set.
    """
    fig = ax.figure
    size = 22 if number.isdigit() else 14     # "under 1" has to clear its neighbors
    lines = [ax.annotate(text, (slot, height), xytext=(0, 0),
                         textcoords='offset points', ha='center', va='bottom',
                         zorder=5, **font)
             for text, font in ((number, dict(fontsize=size, fontweight='bold')),
                                ('of 100', dict(fontsize=13)))]
    renderer = fig.canvas.get_renderer()
    boxes = [line.get_window_extent(renderer) for line in lines]
    to_pt = 72 / fig.dpi
    text_w = max(box.width for box in boxes) * to_pt
    number_h, unit_h = (box.height * to_pt for box in boxes)
    half = _BAR_WIDTH / 2
    (left, foot), (right, top) = ax.transData.transform(
        [(slot - half, 0), (slot + half, height)])

    gap, leading = 5, 1
    text_h = number_h + leading + unit_h
    fits = (text_w + 3 <= (right - left) * to_pt
            and text_h + 2 * gap <= (top - foot) * to_pt)
    bottom = -(gap + text_h) if fits else gap
    ink = _contrast_text(bar_color) if fits else PALETTE['text']
    for line, y in zip(lines, (bottom + unit_h + leading, bottom)):
        line.set_position((0, y))
        line.set_color(ink)


def run_dist(num_simulations, home_runs_scored, away_runs_scored, home_team, away_team,
             home_score, away_score, home_win_percentage, away_win_percentage, tie_percentage,
             formatted_date, images_dir="images"):
    """How often each team scored each number of runs in the simulated games.

    One row of bars per team, the visitor on top, on one shared run axis from
    0 to "10+". Bar heights are out of 100 simulated games, rounded so each
    row adds up to 100. The bar at the team's actual score is solid and is the
    only one with a number on it; the other bars are pale. An actual score
    that came up in fewer than 0.5 of every 100 games, or whose count rounds
    to 0, gets a short solid bar that reads "under 1". Left of each row are
    the team's logo, its name and its actual score; a logo that cannot be
    loaded is left out.

    ``home_runs_scored`` and ``away_runs_scored`` hold one run total per
    simulated game. The footer counts those, so ``num_simulations`` is not
    read; it stays in the signature for existing callers.
    """
    apply_base_style()

    percentages = _pcts(away_win_percentage, home_win_percentage, tie_percentage)
    teams = [(away_team, away_score, away_runs_scored),
             (home_team, home_score, home_runs_scored)]
    peak = max(max(_games_of_100(runs)) for _, _, runs in teams)

    fig = plt.figure(figsize=(12, 8.5), dpi=150)
    try:
        fig.patch.set_facecolor(PALETTE['bg'])
        # The header comes first: the plot takes the height it leaves.
        # width_in is the saved width, a little under the figure's 12 in.
        band_bottom = draw_game_header(
            fig, 'How many runs did each team deserve?',
            _result_lines(away_team, away_score, home_team, home_score,
                          formatted_date, percentages),
            logo=_watermark_logo_rgba(), handle=WATERMARK_HANDLE,
            site=WATERMARK_SITE, width_in=11.4)

        # Two equal rows between the header and the footer, in inches.
        fig_w, fig_h = fig.get_size_inches()
        label_x, left, right = 0.36, 2.85, 11.64
        base, row_gap = 1.40, 0.60
        top = band_bottom * fig_h - 0.55
        row_h = (top - base - row_gap) / 2
        # Above the tallest bar there is always room for a two-line count.
        y_max = peak / (1 - 0.62 / row_h)
        # The labels stop at the first one that clears the tallest bar.
        step = 10 if y_max <= 50 else 20
        ticks = [t for t in range(step, peak + step, step) if t <= y_max]

        axes = []
        for i, (team, score, runs) in enumerate(teams):
            y0 = base + (1 - i) * (row_h + row_gap)
            ax = fig.add_axes([left / fig_w, y0 / fig_h,
                               (right - left) / fig_w, row_h / fig_h],
                              sharex=axes[0] if axes else None,
                              sharey=axes[0] if axes else None)
            axes.append(ax)
            ax.set_facecolor(PALETTE['bg'])
            ax.set_xlim(-0.6, len(_RUN_LABELS) - 0.4)
            ax.set_ylim(0, y_max)

            games = _games_of_100(runs)
            solid = min(int(score), len(_RUN_LABELS) - 1)
            counts = _run_counts(runs)
            under_one = (counts[solid] * 100 / counts.sum() < 0.5
                         or games[solid] == 0)
            heights = [_STUB if under_one and slot == solid else g
                       for slot, g in enumerate(games)]
            color = get_team_color(team_colors, team, idx=0)
            slots = [slot for slot, h in enumerate(heights) if h]
            ax.bar(slots, [heights[slot] for slot in slots], width=_BAR_WIDTH,
                   color=[color if slot == solid else lighten(color, 0.70)
                          for slot in slots],
                   edgecolor=color, linewidth=0.8, zorder=3)
            _draw_count(ax, solid, heights[solid],
                        'under 1' if under_one else str(games[solid]), color)
            _draw_row_label(ax, team, score, label_x)

            ax.set_xticks(range(len(_RUN_LABELS)), _RUN_LABELS)
            ax.set_yticks(ticks)
            ax.tick_params(axis='x', length=0, pad=6, labelsize=15,
                           labelcolor=PALETTE['text'])
            ax.tick_params(axis='y', length=0, pad=5, labelsize=13,
                           labelcolor=PALETTE['text_muted'])
            ax.grid(True, axis='y', linestyle='-', linewidth=1.2,
                    color=PALETTE['grid'])
            ax.grid(False, axis='x')
            ax.set_axisbelow(True)
            for side in ('top', 'right', 'left'):
                ax.spines[side].set_visible(False)
            ax.spines['bottom'].set_color(PALETTE['spine'])
            ax.spines['bottom'].set_linewidth(1.2)
            ax.spines['bottom'].set_zorder(4)

        axes[0].annotate('simulated games out of 100', (0, 1),
                         xycoords='axes fraction', xytext=(0, 5),
                         textcoords='offset points', ha='left', va='bottom',
                         fontsize=13, color=PALETTE['text_muted'])
        axes[1].set_xlabel('Runs scored', fontsize=16, labelpad=5,
                           color=PALETTE['text'])
        fig.text(0.5, 0.33 / fig_h,
                 'Solid bar = the actual score. Based on '
                 f'{len(home_runs_scored):,} simulated games.',
                 ha='center', va='bottom', fontsize=13,
                 color=PALETTE['text_muted'])

        filepath = _out_path(images_dir, away_team, home_team,
                             away_score, home_score, percentages, 'rd')
        finalize(fig, filepath, dpi=200)
    finally:
        plt.close(fig)

def prepare_table_data(df):
    """Prepare and format data for table visualization."""
    df = df.copy()
    
    # Add rank column
    df.insert(0, 'Rank', range(1, len(df) + 1))
    
    # Calculate spray direction if coordinates are available
    if 'coord_x' in df.columns and 'coord_y' in df.columns and 'bat_side' in df.columns:
        df['Spray'] = df.apply(
            lambda row: get_spray_direction(row['coord_x'], row['coord_y'], row['bat_side']), 
            axis=1
        )
    else:
        df['Spray'] = '-'
    
    # Format Result column
    df['Result'] = df['Result'].str.replace('_', ' ').str.title()
    
    # Create xBA (expected batting average) from hit probabilities
    df['xBA'] = ((df['Single Prob'].str.rstrip('%').astype(float) + 
                  df['Double Prob'].str.rstrip('%').astype(float) + 
                  df['Triple Prob'].str.rstrip('%').astype(float) + 
                  df['Hr Prob'].str.rstrip('%').astype(float)) / 100).round(3)
    df['xBA'] = df['xBA'].apply(lambda x: f'.{str(int(x*1000)).zfill(3)}')
    
    # Simplify probability columns - keep only HR probability as it's most impactful
    df['HR%'] = df['Hr Prob']
    
    # Select and reorder columns for clarity (added Spray column)
    columns_to_keep = ['Rank', 'Team', 'Player', 'Launch Speed', 'Launch Angle', 
                       'Spray', 'Result', 'Estimated Bases', 'xBA', 'HR%']
    df = df[columns_to_keep]
    
    # Format launch angle to include degree symbol
    df['Launch Angle'] = df['Launch Angle'].astype(str) + '°'
    
    # Format launch speed
    df['Launch Speed'] = df['Launch Speed'].astype(str) + ' mph'
    
    # Estimated bases to a fixed 2 decimals. .round(2) leaves ragged strings
    # in the rendered column ("3.0", "1.9", "2.29"); the column reads as a
    # number only if every row has the same number of decimals.
    df['Estimated Bases'] = df['Estimated Bases'].apply(lambda x: f'{x:.2f}')
    
    return df

def create_estimated_bases_table(df, away_team, home_team, away_score, home_score,
                               away_win_percentage, home_win_percentage, formatted_date,
                               mlb_team_logos, images_dir):
    """Creates enhanced table visualization of estimated bases statistics with team logos."""

    apply_base_style()

    percentages = _pcts(away_win_percentage, home_win_percentage)

    df = df.copy().head(15)

    if 'team_color' not in df.columns:
        df['team_color'] = df['Team'].apply(
            lambda x: get_team_color(team_colors, x)
        )

    team_color_map = dict(zip(df['Team'], df['team_color']))

    # Store team names before preparing data (for logo lookup)
    team_names = df['Team'].tolist()

    # Prepare data - this now keeps full player names
    df = prepare_table_data(df)

    fig = plt.figure(figsize=(20, 10), dpi=150)
    try:
        fig.patch.set_facecolor(PALETTE['bg'])

        ax = fig.add_subplot(111)
        ax.set_position([0.05, 0.05, 0.9, 0.65])  # [left, bottom, width, height]
        ax.axis('off')
        ax.set_facecolor(PALETTE['bg'])

        # Column widths: Rank, Team, Player, Launch Speed, Launch Angle, Spray, Result, Est Bases, xBA, HR%
        col_widths = [0.05, 0.06, 0.18, 0.10, 0.10, 0.07, 0.08, 0.12, 0.07, 0.07]

        table = ax.table(cellText=df.values,
                        colLabels=df.columns,
                        loc='center',
                        cellLoc='center',
                        colWidths=col_widths)

        create_enhanced_cell_styles_with_logos(table, df, team_color_map)

        table.auto_set_font_size(False)
        table.scale(1.1, 1.5)

        add_team_logos_to_table(ax, table, team_names, mlb_team_logos, df)

        # Dedicated title strip, matching the other three social charts:
        # left-aligned bold title, divider rule, muted subtitle rows.
        tax = title_axes(fig, height_frac=0.13, top_pad=0.02)
        draw_title_block(
            tax,
            "Top 15 Batted Balls by Estimated Total Bases",
            [f"{away_team} {away_score} - {home_team} {home_score}   •   {formatted_date}",
             f"Win Probability: {away_team} {percentages['away']}% • "
             f"{home_team} {percentages['home']}%"],
            title_size=22, subtitle_size=13,
            logo=_watermark_logo_rgba(), handle=WATERMARK_HANDLE,
            site=WATERMARK_SITE)

        filepath = _out_path(images_dir, away_team, home_team,
                             away_score, home_score, percentages,
                             'estimated_bases')
        finalize(fig, filepath, dpi=200)
    finally:
        plt.close(fig)


def create_enhanced_cell_styles_with_logos(table, df, team_color_map):
    """Apply enhanced styling to table cells, hiding team text for logo placement."""

    rank_col = 0
    team_col = 1
    player_col = 2
    bases_col = df.columns.get_loc('Estimated Bases')
    result_col = df.columns.get_loc('Result')
    xba_col = df.columns.get_loc('xBA')

    # Cream-friendly stripe colors
    row_even = PALETTE['row_alt']   # warmer cream
    row_odd  = PALETTE['bg']        # base cream
    cell_edge = '#E6DFD2'

    # Single styling pass — base + alternating fill for every (row, col).
    for (row, col), cell in table.get_celld().items():
        if row == 0:  # Header row
            cell.set_height(0.06)
            cell.set_text_props(weight='bold',
                                fontsize=14 if col == team_col else 15)
            cell.set_facecolor(PALETTE['text'])
            cell.get_text().set_color(PALETTE['bg'])
            cell.set_edgecolor(PALETTE['text'])
            cell.set_linewidth(1.5)
        else:
            cell.set_height(0.055)
            cell.set_text_props(fontsize=14)
            cell.set_edgecolor(cell_edge)
            cell.set_linewidth(0.5)
            cell.set_facecolor(row_even if row % 2 == 0 else row_odd)

    # Per-row highlights — applied AFTER the base pass so they win.
    cmap = plt.cm.YlOrRd
    norm = plt.Normalize(0, 4)
    # Compute the luminance threshold below which white text reads better
    # than dark text against the YlOrRd cmap. Drops the magic 2.5 constant.
    def _needs_white_text(rgba):
        r, g, b = rgba[0], rgba[1], rgba[2]
        return (r * 0.299 + g * 0.587 + b * 0.114) < 0.55

    for row in range(1, len(df) + 1):
        # Rank — bold
        rank_cell = table[(row, rank_col)]
        rank_cell.get_text().set_weight('bold')
        rank_cell.get_text().set_fontsize(14)

        # Team — text hidden so the logo sits in the empty cell.
        # Background was already set in the base pass.
        team_cell = table[(row, team_col)]
        team_cell.get_text().set_alpha(0)

        # Player — slightly smaller font so full names fit.
        player_cell = table[(row, player_col)]
        player_cell.get_text().set_fontsize(13)
        player_cell.get_text().set_color(PALETTE['text'])

        # Estimated bases — YlOrRd gradient with luminance-driven text color.
        # The column is a formatted string for display; the gradient needs
        # the number back.
        bases_value = float(df.iloc[row - 1]['Estimated Bases'])
        bases_cell = table[(row, bases_col)]
        rgba = cmap(norm(bases_value))
        bases_cell.set_facecolor(rgba)
        bases_cell.get_text().set_weight('bold')
        bases_cell.get_text().set_fontsize(14)
        bases_cell.get_text().set_color('white' if _needs_white_text(rgba) else PALETTE['text'])

        # Result — semantic colors warmed for cream background.
        result = df.iloc[row - 1]['Result']
        result_cell = table[(row, result_col)]
        if result == 'Out':
            result_cell.set_facecolor('#F7DEDA')
            result_cell.get_text().set_color('#A6362B')
        elif result == 'Home Run':
            result_cell.set_facecolor('#DDECDC')
            result_cell.get_text().set_color('#2E7D32')
        elif result in ['Single', 'Double', 'Triple']:
            result_cell.set_facecolor('#DDE7F4')
            result_cell.get_text().set_color('#1A4F8B')

        # xBA — highlight high values
        xba_value = float(df.iloc[row - 1]['xBA'])
        xba_cell = table[(row, xba_col)]
        if xba_value >= 0.500:
            xba_cell.get_text().set_weight('bold')
            xba_cell.get_text().set_color('#2E7D32')
        elif xba_value >= 0.300:
            xba_cell.get_text().set_color('#1A4F8B')


# The player contributions chart, laid out in inches so that every game's image
# is the same size. The saved image is the content plus finalize()'s padding.
_PLAYERS_W, _PLAYERS_MARGIN = 12.0, 0.36
_PLAYERS_SAVED_W = _PLAYERS_W - 2 * _PLAYERS_MARGIN + 0.2
_PLAYERS_LEFT = 0.54                 # titles and pictures, level with the header's text
_PLAYERS_MARK_W, _PLAYERS_MARK_H = 0.44, 0.35     # a row's photo or logo fits in this
_PLAYERS_NAME_X, _PLAYERS_NAME_W = 1.12, 2.25
_PLAYERS_STAT_X = 4.02               # right edge of "16 BF"
_PLAYERS_BARS = (4.16, 11.46)        # left and right edge of the bars and their values
_PLAYERS_VALUE_W = 0.80              # room for a value past the end of a bar
_PLAYERS_ROW_H = 0.42
_PLAYERS_HITTERS, _PLAYERS_PITCHERS = 12, 10      # rows each panel has room for
_PLAYERS_NAME_PT, _PLAYERS_VALUE_PT, _PLAYERS_TEXT_PT = 14, 14, 13


def _checked_rates(rates):
    """``rates`` when both of its numbers can be used, otherwise None."""
    if rates is None:
        return None
    try:
        good = all(isinstance(rates[role], Real) and np.isfinite(rates[role])
                   and rates[role] > 0 for role in ('starter', 'reliever'))
    except (KeyError, TypeError):
        good = False
    if good:
        return rates
    print("Warning: replacement_rates needs a positive 'starter' and 'reliever' "
          "number; drawing bases allowed instead")
    return None


def _bases_saved(pitcher, rates, starter_min_batters):
    """What a replacement allows to as many batters, minus what he allowed."""
    role = 'starter' if pitcher['bf'] >= starter_min_batters else 'reliever'
    return rates[role] * pitcher['bf'] - pitcher['total']


def _rank_by_bases_saved(pitchers, rates, starter_min_batters,
                         limit=_PLAYERS_PITCHERS):
    """The pitchers to draw, best first, each with its ``'saved'`` added.

    Past ``limit`` the largest values in either direction stay, so a costly
    outing is never the one left out. A tie goes to the pitcher who faced more
    batters, then to the name.
    """
    scored = [(key, {**p, 'saved': _bases_saved(p, rates, starter_min_batters)})
              for key, p in pitchers.items()]

    def then(entry):
        (name, _), pitcher = entry
        return -pitcher['bf'], name

    kept = sorted(scored, key=lambda e: (-abs(e[1]['saved']), *then(e)))[:limit]
    return sorted(kept, key=lambda e: (-e[1]['saved'], *then(e)))


def _signed_bases(value):
    """'+2.6', '-2.0', or '0.0' for anything that rounds to zero."""
    text = f'{value:+.1f}'
    return '0.0' if float(text) == 0 else text


def _row_name(full_name):
    """'B. Snell'. Too wide for its column, it loses the initial, then letters."""
    def fits(text):
        return _line_ems(text) * _PLAYERS_NAME_PT / 72 <= _PLAYERS_NAME_W

    first, _, rest = full_name.strip().partition(' ')
    if not rest:
        rest = first
    elif fits(f'{first[0]}. {rest}'):
        return f'{first[0]}. {rest}'
    if fits(rest):
        return rest
    while not fits(rest + '...'):
        rest = rest[:-1]
    return rest.rstrip(' -.') + '...'


def _round_photo(photo, side=160):
    """A photo's middle square, cut to a circle. Clear pixels stay clear."""
    h, w = photo.shape[:2]
    edge = min(h, w)
    top, left = (h - edge) // 2, (w - edge) // 2
    square = Image.fromarray(photo[top:top + edge, left:left + edge]).convert('RGBA')
    rgba = np.array(square.resize((side, side), Image.LANCZOS))
    y, x = np.ogrid[:side, :side]
    center = (side - 1) / 2
    inside = np.clip(side / 2 - np.hypot(x - center, y - center) + 0.5, 0, 1)
    rgba[..., 3] = (rgba[..., 3] * inside).astype(np.uint8)
    return rgba


def _shrink_mark(mark, height):
    """The picture at ``height`` pixels, or as it is when it is no taller.

    matplotlib shrinks a picture by skipping pixels, which leaves ragged edges.
    """
    h, w = mark.shape[:2]
    if h <= height:
        return mark
    size = (max(1, round(w * height / h)), height)
    return np.asarray(Image.fromarray(mark).resize(size, Image.LANCZOS))


def _player_photo(name, player_id_map, player_photos):
    """The player's photo as a circle, or None.

    With ``player_photos`` nothing is loaded: a player has a photo there or none.
    """
    player_id = (player_id_map or {}).get(name)
    if player_id is None:
        return None
    if player_photos is None:
        photo = _load_headshot(player_id)
    else:
        photo = player_photos.get(player_id)
    if photo is None:
        return None
    try:
        return _round_photo(np.asarray(photo))
    except Exception as e:
        print(f"Could not use the photo of {name}: {e}")
        return None


def _players_panel(fig, label, y0, n_rows, zero_in, per_base):
    """Axes for one panel's bars. x is in bases, and row 0 is the top row.

    ``zero_in`` is where zero sits, in inches from the left edge of the bars,
    and ``per_base`` is the length of one base in inches.
    """
    fig_w, fig_h = fig.get_size_inches()
    left, right = _PLAYERS_BARS
    ax = fig.add_axes([left / fig_w, y0 / fig_h, (right - left) / fig_w,
                       n_rows * _PLAYERS_ROW_H / fig_h], label=label)
    ax.set_xlim(-zero_in / per_base, (right - left - zero_in) / per_base)
    ax.set_ylim(n_rows - 0.5, -0.5)
    ax.axis('off')
    return ax


def _draw_player_rows(ax, entries, unit, logos, photo_of):
    """One row per player: picture, name, batters, bar, and the value once.

    An entry with ``'saved'`` gets one bar from zero in either direction. Any
    other gets its batted balls and its walks end to end, each with its own
    number inside when the player has both and the number fits.
    """
    fig = ax.figure
    fig_w = fig.get_size_inches()[0]
    renderer = fig.canvas.get_renderer()
    across = blended_transform_factory(fig.transFigure, ax.transData)
    ink, gap = PALETTE['text'], 5             # points from a bar to its value

    for row, ((name, team), stats) in enumerate(entries):
        photo = photo_of(name)
        mark = logos.get(team) if photo is None else photo
        if mark is not None:
            h, w = mark.shape[:2]
            height = min(_PLAYERS_MARK_H, _PLAYERS_MARK_W * h / w)
            place_mark(ax, _shrink_mark(mark, round(height * 200)),      # 200: the save's dpi
                       ((_PLAYERS_LEFT + _PLAYERS_MARK_W / 2) / fig_w, row),
                       height * fig.dpi, disc=False, xycoords=across)
        ax.text(_PLAYERS_NAME_X / fig_w, row, _row_name(name), transform=across,
                ha='left', va='center', fontsize=_PLAYERS_NAME_PT, color=ink)
        ax.text(_PLAYERS_STAT_X / fig_w, row, f"{stats[unit.lower()]} {unit}",
                transform=across, ha='right', va='center',
                fontsize=_PLAYERS_TEXT_PT, color=PALETTE['text_muted'])

        color = get_team_color(team_colors, team)
        if 'saved' in stats:
            end = stats['saved']
            value = _signed_bases(end)
            ax.barh(row, end, height=0.72, color=color, linewidth=0)
        else:
            end = stats['total']
            value = f'{end:.1f}'
            contact, walks = stats['batted_balls'], stats['walks']
            parts = [(0, contact, color, f'{contact:.1f}'),
                     (contact, walks, lighten(color, 0.5), f'{walks:.0f}')]
            for start, length, fill, number in parts:
                ax.barh(row, length, left=start, height=0.72, color=fill,
                        edgecolor=PALETTE['bg'], linewidth=0.6)
                if not (contact > 0 and walks > 0):
                    continue
                text = ax.text(start + length / 2, row, number, ha='center',
                               va='center', fontsize=_PLAYERS_TEXT_PT,
                               fontweight='bold', color=_contrast_text(fill))
                x0, x1 = ax.transData.transform([(start, row), (start + length, row)])[:, 0]
                if text.get_window_extent(renderer).width + 0.12 * fig.dpi > x1 - x0:
                    text.remove()
        worse = value.startswith('-')
        ax.annotate(value, (end if worse else max(end, 0), row),
                    xytext=(-gap if worse else gap, 0), textcoords='offset points',
                    ha='right' if worse else 'left', va='center',
                    fontsize=_PLAYERS_VALUE_PT, fontweight='bold', color=ink)

    ax.plot([0, 0], [-0.5, len(entries) - 0.5], color=PALETTE['spine'],
            linewidth=1.5, zorder=4, clip_on=False)


def _draw_players_legend(fig, y, teams):
    """What a bar's two shades mean, in both teams' colors, on one line."""
    fig_w, fig_h = fig.get_size_inches()
    x, width, height = _PLAYERS_LEFT, 0.17, 0.17
    colors_of = [get_team_color(team_colors, team) for team in teams]
    for label, amount in (('Batted balls (estimated bases)', 0),
                          ('Walks and hit-by-pitches (1 base each)', 0.5)):
        for color in colors_of:
            fig.add_artist(Rectangle((x / fig_w, (y - height / 2) / fig_h),
                                     width / fig_w, height / fig_h,
                                     transform=fig.transFigure, linewidth=0,
                                     facecolor=lighten(color, amount)))
            x += width
        x += 0.10
        fig.text(x / fig_w, y / fig_h, label, ha='left', va='center',
                 fontsize=_PLAYERS_TEXT_PT, color=PALETTE['text'])
        x += _line_ems(label) * _PLAYERS_TEXT_PT / 72 + 0.45


def player_contribution_chart(home_outcomes, away_outcomes, home_team, away_team,
                             home_score, away_score, home_win_percentage, away_win_percentage,
                             tie_percentage, mlb_team_logos, formatted_date, images_dir="images",
                             player_id_map=None, precomputed_home=None, precomputed_away=None,
                             replacement_rates=None, starter_min_batters=15,
                             player_photos=None):
    """
    Which hitters and which pitchers helped their team most, best on top.

    The top panel is the twelve hitters with the most estimated bases, split
    into batted balls and walks (one base each, hit-by-pitches included). The
    bottom panel is up to ten pitchers. One base is the same length in both,
    and the image is the same size for every game.

    With ``replacement_rates`` the pitchers are ranked by bases saved: the rate
    times the batters faced, minus the estimated bases allowed. Bars run right
    of zero for bases saved and left for worse than a replacement. Without it
    the panel is the ten who allowed the most estimated bases.

    Args:
        player_id_map: Player name to player id, for the photos
        precomputed_home, precomputed_away: play_id to estimated bases. A ball
            that is not in there is priced with the model.
        replacement_rates: {'starter': x, 'reliever': y}, the estimated bases a
            replacement pitcher allows per batter faced
        starter_min_batters: Batters faced from which a pitcher is held to the
            starter rate
        player_photos: Player id to an RGBA array of any size. When it is given,
            no photo is loaded here, and a player without one gets the team's
            logo. When it is None, the photos in player_id_map are downloaded.
    """
    apply_base_style()

    percentages = _pcts(away_win_percentage, home_win_percentage, tie_percentage)

    # ------- Aggregate outcomes -------
    player_contributions = {}   # (name, team) -> {batted_balls, walks, pa, total}
    pitcher_contributions = {}  # (name, team) -> {batted_balls, walks, bf, total}

    for team, team_outcomes, team_name in [(home_team, home_outcomes, home_team),
                                           (away_team, away_outcomes, away_team)]:
        opposing_team = away_team if team_name == home_team else home_team
        precomputed = precomputed_home if team_name == home_team else precomputed_away

        for outcome in team_outcomes:
            if not (isinstance(outcome, tuple) and len(outcome) >= 3):
                continue
            outcome_data, event_type, player_name = outcome[0], outcome[1], outcome[2]
            pitcher_name = outcome[3] if len(outcome) >= 4 else None

            # --- Hitter ---
            player_key = (player_name, team_name)
            if player_key not in player_contributions:
                player_contributions[player_key] = {'batted_balls': 0, 'walks': 0, 'pa': 0, 'total': 0}

            if outcome_data == 'walk':
                player_contributions[player_key]['walks'] += 1
                player_contributions[player_key]['total'] += 1
                player_contributions[player_key]['pa'] += 1
                if pitcher_name:
                    p_key = (pitcher_name, opposing_team)
                    if p_key not in pitcher_contributions:
                        pitcher_contributions[p_key] = {'batted_balls': 0, 'walks': 0, 'bf': 0, 'total': 0}
                    pitcher_contributions[p_key]['walks'] += 1
                    pitcher_contributions[p_key]['total'] += 1
                    pitcher_contributions[p_key]['bf'] += 1
            elif outcome_data == 'strikeout':
                player_contributions[player_key]['pa'] += 1
                if pitcher_name:
                    p_key = (pitcher_name, opposing_team)
                    if p_key not in pitcher_contributions:
                        pitcher_contributions[p_key] = {'batted_balls': 0, 'walks': 0, 'bf': 0, 'total': 0}
                    pitcher_contributions[p_key]['bf'] += 1
            elif isinstance(outcome_data, dict) and 'launch_speed' in outcome_data:
                player_contributions[player_key]['pa'] += 1
                try:
                    play_id = outcome_data.get('play_id')
                    if precomputed is not None and play_id is not None and play_id in precomputed:
                        estimated_bases = precomputed[play_id]
                    else:
                        pipeline = _get_model()
                        features = prepare_batted_ball_features(
                            launch_speed=outcome_data['launch_speed'],
                            launch_angle=outcome_data['launch_angle'],
                            venue_name=outcome_data.get('venue_name', 'Unknown'),
                            coord_x=outcome_data.get('coord_x'),
                            coord_y=outcome_data.get('coord_y'),
                            bat_side=outcome_data.get('bat_side'),
                            temp_f=outcome_data.get('temp_f'),
                            roof_closed=outcome_data.get('roof_closed', False)
                        )
                        probs = pipeline.predict_proba(features)[0]
                        estimated_bases = probs[1]*1 + probs[2]*2 + probs[3]*3 + probs[4]*4

                    player_contributions[player_key]['batted_balls'] += estimated_bases
                    player_contributions[player_key]['total'] += estimated_bases

                    if pitcher_name:
                        p_key = (pitcher_name, opposing_team)
                        if p_key not in pitcher_contributions:
                            pitcher_contributions[p_key] = {'batted_balls': 0, 'walks': 0, 'bf': 0, 'total': 0}
                        pitcher_contributions[p_key]['batted_balls'] += estimated_bases
                        pitcher_contributions[p_key]['total'] += estimated_bases
                        pitcher_contributions[p_key]['bf'] += 1
                except Exception as e:
                    print(f"Error calculating estimated bases for {player_name}: {e}")

    sorted_hitters = sorted(player_contributions.items(), key=lambda x: x[1]['total'],
                            reverse=True)[:_PLAYERS_HITTERS]
    if not sorted_hitters:
        print("No player contributions found")
        return

    rates = _checked_rates(replacement_rates)
    if rates:
        pitchers = _rank_by_bases_saved(pitcher_contributions, rates, starter_min_batters)
        ends = [p['saved'] for _, p in pitchers]
    else:
        pitchers = sorted(pitcher_contributions.items(), key=lambda x: x[1]['total'],
                          reverse=True)[:_PLAYERS_PITCHERS]
        ends = [p['total'] for _, p in pitchers]

    # One length per base for both panels, the longest that leaves room for the
    # values: past the right end of the bars, and past the left end when a
    # pitcher was worse than a replacement.
    bars_w = _PLAYERS_BARS[1] - _PLAYERS_BARS[0]
    best, worst = max([0, *ends]), -min([0, *ends])
    left_pad = _PLAYERS_VALUE_W if worst else 0
    per_base = min(
        (bars_w - _PLAYERS_VALUE_W) / max(sorted_hitters[0][1]['total'], 1),
        (bars_w - _PLAYERS_VALUE_W - left_pad) / max(best + worst, 1))

    # ------- Heights in inches, from the bottom up -------
    hit_rows_h = _PLAYERS_HITTERS * _PLAYERS_ROW_H
    pitch_rows_h = _PLAYERS_PITCHERS * _PLAYERS_ROW_H
    pitch_y = 0.14
    pitch_title_y = pitch_y + pitch_rows_h + 0.62
    rule_y = pitch_title_y + 0.42 if pitchers else 0.10
    hit_y = rule_y + 0.18
    hit_title_y = hit_y + hit_rows_h + 0.62
    band_h = GAME_BAND_SHARE * _PLAYERS_SAVED_W
    fig_w, fig_h = _PLAYERS_W, hit_title_y + 0.42 + band_h

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=150)
    try:
        fig.patch.set_facecolor(PALETTE['bg'])
        draw_game_header(
            fig, 'Who contributed most?',
            _result_lines(away_team, away_score, home_team, home_score,
                          formatted_date, percentages),
            logo=_watermark_logo_rgba(), handle=WATERMARK_HANDLE,
            site=WATERMARK_SITE, width_in=_PLAYERS_SAVED_W)

        def heading(y, text):
            fig.text(_PLAYERS_LEFT / fig_w, y / fig_h, text, ha='left', va='center',
                     fontsize=18, fontweight='bold', color=PALETTE['text'],
                     fontfamily=heading_font())

        # A line across the whole content. It also holds the image's width.
        fig.add_artist(Line2D([_PLAYERS_MARGIN / fig_w, 1 - _PLAYERS_MARGIN / fig_w],
                              [rule_y / fig_h] * 2, transform=fig.transFigure,
                              color=PALETTE['grid'], linewidth=1.5,
                              solid_capstyle='butt'))

        logos = {team: _row_logo(team) for team in (away_team, home_team)}

        def photo_of(name):
            return _player_photo(name, player_id_map, player_photos)

        heading(hit_title_y, 'Hitting: estimated bases')
        _draw_players_legend(fig, hit_title_y - 0.36, (away_team, home_team))
        _draw_player_rows(
            _players_panel(fig, 'hitting', hit_y, _PLAYERS_HITTERS, 0, per_base),
            sorted_hitters, 'PA', logos, photo_of)

        if pitchers:
            heading(pitch_title_y, 'Pitching: bases saved vs a replacement arm'
                    if rates else 'Pitching: bases allowed')
            if rates:
                fig.text(_PLAYERS_LEFT / fig_w, (pitch_title_y - 0.36) / fig_h,
                         'Bases saved: what a replacement pitcher would have allowed '
                         'to the same batters, minus what this pitcher allowed.',
                         ha='left', va='center', fontsize=_PLAYERS_TEXT_PT,
                         color=PALETTE['text_muted'])
            _draw_player_rows(
                _players_panel(fig, 'pitching', pitch_y, _PLAYERS_PITCHERS,
                               left_pad + worst * per_base, per_base),
                pitchers, 'BF', logos, photo_of)

        filepath = _out_path(images_dir, away_team, home_team,
                             away_score, home_score, percentages,
                             'player_contributions')
        finalize(fig, filepath, dpi=200)
    finally:
        plt.close(fig)


# =============================================================================
# SPRAY CHART VISUALIZATION
# =============================================================================

def get_logo_team_name(short_name):
    """Convert short team name to logo lookup name."""
    return TEAM_LOGO_MAP.get(short_name, short_name)


def get_display_team_name(short_name):
    """Convert short team name to full display name."""
    return TEAM_DISPLAY_MAP.get(short_name, short_name)


def get_spray_direction(coord_x, coord_y, bat_side):
    """
    Calculate spray direction category for display in tables.

    Uses the calibrated rendering vertex, so the displayed Pull/Center/Oppo
    label intentionally differs from the model's internal `spray_direction`
    feature, which stays on the frozen legacy vertex it was trained with. See
    calculate_spray_angle_calibrated.

    Returns:
        str: 'Pull', 'Center', 'Oppo', or '-' if data unavailable
    """
    if coord_x is None or coord_y is None or bat_side is None:
        return '-'
    if pd.isna(coord_x) or pd.isna(coord_y) or pd.isna(bat_side):
        return '-'

    spray_angle = calculate_spray_angle_calibrated(coord_x, coord_y)
    if bat_side == 'L':
        spray_angle = -spray_angle

    if spray_angle < -15:
        return 'Pull'
    elif spray_angle > 15:
        return 'Oppo'
    else:
        return 'Center'

def calculate_landing_distance(launch_speed, launch_angle):
    """
    Estimate where a batted ball lands using projectile physics.
    
    Uses projectile motion with empirically-tuned drag factors.
    For ground balls (negative launch angle), estimates roll distance.
    
    Args:
        launch_speed: Exit velocity in mph
        launch_angle: Launch angle in degrees
    
    Returns:
        float: Estimated landing distance in feet
    """
    v_fps = launch_speed * 1.467  # mph to ft/s
    theta_rad = np.radians(launch_angle)
    g = 32.174  # ft/s²
    
    # Ground balls (land immediately, then roll)
    if launch_angle <= 0:
        roll_distance = 30 + (launch_speed - 50) * 1.2
        return np.clip(roll_distance, 20, 150)
    
    # Projectile motion base distance
    base_distance = (v_fps ** 2 * np.sin(2 * theta_rad)) / g
    
    # Drag factors tuned to match expected distances
    if launch_angle <= 10:
        drag_factor = 0.78  # Low liners
    elif launch_angle <= 20:
        drag_factor = 0.72  # Line drives
    elif launch_angle <= 30:
        drag_factor = 0.64  # Optimal fly balls
    elif launch_angle <= 40:
        drag_factor = 0.54  # Fly balls
    elif launch_angle <= 50:
        drag_factor = 0.45  # High fly balls
    else:
        drag_factor = 0.33  # Pop-ups
    
    return np.clip(base_distance * drag_factor, 20, 500)


def calculate_expected_bases_for_spray(outcome_dict, pipeline):
    """
    Calculate expected bases for a batted ball in spray chart context.

    Returns:
        float: Expected bases (0-4 scale)
    """
    try:
        features = prepare_batted_ball_features(
            launch_speed=outcome_dict['launch_speed'],
            launch_angle=outcome_dict['launch_angle'],
            venue_name=outcome_dict['venue_name'],
            coord_x=outcome_dict.get('coord_x'),
            coord_y=outcome_dict.get('coord_y'),
            bat_side=outcome_dict.get('bat_side'),
            temp_f=outcome_dict.get('temp_f'),
            roof_closed=outcome_dict.get('roof_closed', False)
        )
        probs = pipeline.predict_proba(features)[0]
        return probs[1]*1 + probs[2]*2 + probs[3]*3 + probs[4]*4
    except Exception:
        return 0.5


# The spray chart's dots: one step per base, from an out to a home run.
_STEP_LABELS = ('Out', '1B', '2B', '3B', 'HR')
_DOT_DIAMETERS = (7.0, 11.0, 14.0, 16.5, 19.0)    # points; the area grows evenly
_DOT_EDGE = 0.8                                   # points

# The spray chart's layout, in inches.
_SPRAY_W = 12.0              # figure width
_SPRAY_MARGIN = 0.36         # figure edge to field, left and right
_FIELD_GAP = 0.24            # between the two fields
_FIELD_W = (_SPRAY_W - 2 * _SPRAY_MARGIN - _FIELD_GAP) / 2
_FIELD_H = 4.10
_SPRAY_H = 7.15              # figure height
_FIELD_BOTTOM = 0.45         # figure bottom to field, room for the footer
_HEADING_H = 0.82            # field to the top of the team heading
_PARTS_ROW_H = 0.23          # a second row in the heading's parts line
_SPRAY_SAVED_W = 11.48       # expected saved width
_SPRAY_TEXT = 13             # points; the smallest text on the chart
_PARTS_TEXT = 14             # points; the parts line

_HALO = withStroke(linewidth=3, foreground='white')    # behind text on a field
_FENCE_COLOR = '#3F3A33'
_FENCE_TEXT_GAP = 6          # plot units from the fence to a distance text


def _bases_step(xbases):
    """Estimated bases as a step from 0 (an out) to 4 (a home run).

    The nearest whole base, a half going up. Not a number is step 0.
    """
    if pd.isna(xbases):
        return 0
    return int(min(max(xbases + 0.5, 0), 4))


def _step_colors():
    """The five steps' fill colors, read from PALETTE when called."""
    xbh, hr = to_rgb(PALETTE['xbh']), to_rgb(PALETTE['hr'])
    return [lighten(PALETTE['out'], 0.35),
            to_rgb(PALETTE['single']),
            xbh,
            tuple((a + b) / 2 for a, b in zip(xbh, hr)),
            hr]


def _dot_radius(xbases):
    """A ball's dot radius in points, its edge included."""
    return (_DOT_DIAMETERS[_bases_step(xbases)] + _DOT_EDGE) / 2


def get_stadium_fence_curve(venue_name):
    """
    Generate fence curve points for a specific stadium.

    Supports two data formats in STADIUM_DIMENSIONS:
      1. List of (angle, distance) tuples — used directly (new format)
      2. Dict with named keys (LF, LCF, CF, etc.) — converted via key_to_angle mapping (legacy)

    Waypoints are converted to Cartesian directly (no polar interpolation).
    matplotlib connects them with straight lines, so straight walls like
    Fenway's Green Monster render as straight lines instead of circular arcs.

    Returns:
        tuple: (x_coords, y_coords, dims_raw, angles_deg, distances_plot)
    """
    dims_raw = STADIUM_DIMENSIONS.get(venue_name, DEFAULT_STADIUM_DIMENSIONS)

    if isinstance(dims_raw, list):
        angle_dist_pairs = list(dims_raw)
    else:
        # Legacy dict format — convert using key-to-angle mapping
        key_to_angle = {
            'LF': -45,
            'LCF': -22.5,
            'DLCF': -15,
            'CF': 0,
            'RCF': 22.5,
            'DRCF': 30,
            'RF': 45,
        }
        angle_dist_pairs = [(angle, dims_raw[key])
                            for key, angle in key_to_angle.items() if key in dims_raw]

    angle_dist_pairs.sort(key=lambda x: x[0])

    angles_deg = np.array([p[0] for p in angle_dist_pairs])
    distances_ft = np.array([p[1] for p in angle_dist_pairs])
    distances_plot = distances_ft * FEET_TO_PLOT

    # Convert to Cartesian directly — straight lines between waypoints
    angles_rad = np.radians(90 - angles_deg)
    x_coords = distances_plot * np.cos(angles_rad)
    y_coords = distances_plot * np.sin(angles_rad)

    return x_coords, y_coords, dims_raw, angles_deg, distances_plot


def draw_baseball_field(ax, venue_name='default', foul_line_length=None):
    """
    Draw baseball field with stadium-specific fence dimensions.
    Grass fills only to the fence line.

    Each foul line is white on the grass and dark past the fence, where the
    page behind it is pale. ``foul_line_length`` is in plot units and defaults
    to 48 ft past the park's deepest fence. The two corner distances sit
    beside the foul line, in foul ground, so the line never crosses them.

    Returns:
        list[matplotlib.text.Text]: the three fence distance labels (LF, CF,
        RF), so callers placing their own labels can measure and avoid them.
    """
    fence_x, fence_y, dims, smooth_angles, smooth_distances = get_stadium_fence_curve(venue_name)

    # Vivid field colors — the cream figure background is subtle enough
    # that the field can keep its natural saturation and still read well.
    grass_color = '#9FCB8A'
    dirt_color  = '#D2B48C'
    line_color  = '#FFFFFF'
    grass_edge  = '#3F8741'

    # Create outfield grass polygon (follows fence curve)
    grass_vertices = [(0, 0)]
    for x, y in zip(fence_x, fence_y):
        grass_vertices.append((x, y))
    grass_vertices.append((0, 0))

    grass_polygon = Polygon(grass_vertices, facecolor=grass_color,
                           edgecolor=grass_edge, linewidth=2, alpha=0.6, zorder=1)
    ax.add_patch(grass_polygon)
    
    # Infield dirt — real grass-dirt arc is ~95ft from home plate
    infield_radius = 95 * FEET_TO_PLOT  # ~23.75 plot units
    infield = patches.Wedge(
        center=(0, 0), r=infield_radius,
        theta1=45, theta2=135,
        facecolor=dirt_color, edgecolor='none', alpha=0.5, zorder=2
    )
    ax.add_patch(infield)
    
    # Extract max distance and LF/CF/RF for labels
    if isinstance(dims, list):
        max_fence_ft = max(dist for _, dist in dims)
        lf_dist = dims[0][1]   # First point (most negative angle)
        rf_dist = dims[-1][1]  # Last point (most positive angle)
        # CF: find point closest to 0°
        cf_dist = min(dims, key=lambda p: abs(p[0]))[1]
    else:
        max_fence_ft = max(dims.values())
        lf_dist = dims['LF']
        cf_dist = dims['CF']
        rf_dist = dims['RF']

    # Foul lines (extend past fence for HR visibility)
    if foul_line_length is None:
        foul_line_length = max_fence_ft * FEET_TO_PLOT + 12

    for side, dist_ft in ((-1, lf_dist), (1, rf_dist)):
        fence, end = np.sqrt(0.5) * np.array([dist_ft * FEET_TO_PLOT, foul_line_length])
        ax.plot([0, side * fence], [0, fence], color=line_color,
                linewidth=2, alpha=0.8, zorder=3)
        ax.plot([side * fence, side * end], [fence, end], color=_FENCE_COLOR,
                linewidth=2, zorder=3)

    # Fence line
    ax.plot(fence_x, fence_y, color=_FENCE_COLOR, linewidth=2.5, zorder=4)

    # Distance labels just outside the fence. A corner label hangs below and
    # outside the point where its foul line meets the fence.
    lf, rf = (np.sqrt(0.5) * d * FEET_TO_PLOT for d in (lf_dist, rf_dist))
    beside = np.sqrt(0.5) * _FENCE_TEXT_GAP / 2
    fence_label_texts = [
        ax.text(x, y, f"{dist_ft}'", ha=ha, va=va, fontsize=_SPRAY_TEXT,
                color=_FENCE_COLOR, fontweight='bold', path_effects=[_HALO],
                zorder=11)              # over a ball that lands on the number
        for x, y, dist_ft, ha, va in (
            (-lf - beside, lf - beside, lf_dist, 'right', 'top'),
            (0, cf_dist * FEET_TO_PLOT + _FENCE_TEXT_GAP, cf_dist, 'center', 'bottom'),
            (rf + beside, rf - beside, rf_dist, 'left', 'top'))]

    # Home plate — real proportions: 17" front, 8.5" sides, 12" back edges
    # Scaled so half-width = 2.5 plot units; back depth = sqrt(12²-8.5²)/8.5 * 2.5
    hp_hw = 2.5   # half-width
    hp_sd = 2.5   # side depth (8.5" / 8.5" * 2.5)
    hp_bd = 2.49  # back-edge depth (sqrt(71.75) / 8.5 * 2.5)
    home_plate = Polygon([
        (-hp_hw,  2.0),   # front left  (faces pitcher)
        ( hp_hw,  2.0),   # front right
        ( hp_hw, -0.5),   # right corner
        ( 0,     -3.0),   # point       (faces catcher)
        (-hp_hw, -0.5),   # left corner
    ], closed=True, facecolor='white', edgecolor='black', linewidth=1, zorder=6)
    ax.add_patch(home_plate)

    return fence_label_texts


# The white halo around a name label extends past the text itself, and a label
# that merely touches a fence text still reads as a collision. Both are covered
# by padding every measured box.
_LABEL_BOX_PAD_PX = 4


def _padded_box(box):
    """A display-space bbox grown by the label's own chrome."""
    return Bbox.from_extents(box.x0 - _LABEL_BOX_PAD_PX,
                             box.y0 - _LABEL_BOX_PAD_PX,
                             box.x1 + _LABEL_BOX_PAD_PX,
                             box.y1 + _LABEL_BOX_PAD_PX)


def _measuring_renderer(fig):
    """A renderer whose transforms match what will be saved, or None.

    The draw settles the equal-aspect axes box, without which every pixel
    measurement is taken against a stale axes position. A canvas that cannot
    produce a renderer (a non-Agg backend) leaves the caller on its
    approximate data-coordinate scoring rather than failing the chart.
    """
    try:
        fig.canvas.draw()
        return fig.canvas.get_renderer()
    except (AttributeError, ValueError):
        return None


def _covers_dot(box, dot):
    """Whether a display-space bbox reaches into a dot, ``(x, y, radius)``."""
    x, y, radius = dot
    dx = max(box.x0 - x, 0, x - box.x1)
    dy = max(box.y0 - y, 0, y - box.y1)
    return np.hypot(dx, dy) < radius


def _crosses_dot(line, dot):
    """Whether a line, as two points, passes through a dot."""
    start, along, center = line[0], line[1] - line[0], np.array(dot[:2])
    share = np.clip((center - start) @ along / max(along @ along, 1e-9), 0, 1)
    return np.hypot(*(start + share * along - center)) < dot[2]


def _name_line(box, dot):
    """The line from a name's bbox to the edge of its dot, as two points."""
    center, radius = np.array(dot[:2]), dot[2]
    start = np.clip(center, box.min, box.max)
    toward_name = (start - center) / np.hypot(*(start - center))
    return np.array([start, center + radius * toward_name])


def _place_spray_labels(ax, team_bbs, x_extent, axis_limit,
                        min_xbases=None, max_labels=10, fallback_top=3,
                        *, extra_obstacles=None):
    """Name the hitters of the best-hit balls, each name beside its own dot.

    Scores 10 candidate offsets per label to avoid overlaps with other labels,
    stay inside axis bounds, and prefer positions below the dot. A thin gray
    line runs from the name to its dot. The candidates are then checked as
    drawn, the near ones first. A name has to be inside the field's limits,
    clear of the fence distances and the other names, off its own dot, and off
    every dot worth a single or more. The first spot that also keeps the name
    and its line off all other dots wins. Without one, the name may cover an
    out's dot, and its line may cross another dot. A name with no such spot is
    dropped.

    Selection rule:
      - If ``min_xbases`` is set, label every ball with ``xbases >= min_xbases``
        (capped at ``max_labels`` highest-xbases balls to prevent label hell on
        slug-fests). If nothing clears the threshold, fall back to the top
        ``fallback_top`` by xbases so quiet games still get callouts.
      - If ``min_xbases`` is None, label the top 5 by xbases (legacy behavior).

    Parameters
    ----------
    ax : matplotlib Axes
    team_bbs : list[dict]
        Batted ball dicts with keys 'x', 'y', 'xbases', 'last_name'.
    x_extent : float
        Half-width of the x-axis (symmetric about 0).
    axis_limit : float
        Upper y-axis limit.
    min_xbases : float or None
        Threshold for inclusion. None preserves legacy top-5 behavior.
    max_labels : int
        Cap on labels when ``min_xbases`` is used.
    fallback_top : int
        Number of top-xbases balls to label if nothing clears ``min_xbases``.
    extra_obstacles : list or None
        Fixed texts the labels must avoid: either the ``Text`` artists
        ``draw_baseball_field`` returns, or ``(x, y, ha)`` anchors in data
        coords with ``va='bottom'``. Anchors seed the overlap scoring as
        already-placed labels; artists additionally join the pixel check
        below, which is the one that can actually see where a text landed.
    """
    sorted_bbs = sorted(team_bbs, key=lambda b: b['xbases'], reverse=True)

    if min_xbases is not None:
        threshold_hits = [bb for bb in sorted_bbs if bb['xbases'] >= min_xbases]
        if threshold_hits:
            top_bbs = threshold_hits[:max_labels]
        else:
            top_bbs = sorted_bbs[:fallback_top]
    else:
        top_bbs = sorted_bbs[:5]

    top_bbs = [bb for bb in top_bbs if bb['last_name']]

    if not top_bbs:
        return

    # Candidate offsets (dx, dy in points) and alignment hints
    # (offset_pts_x, offset_pts_y, ha, va). All of them clear the largest dot.
    _CANDIDATES = [
        ( 11, -11, 'left',   'top'),      # below-right
        (-11, -11, 'right',  'top'),      # below-left
        ( 11,  11, 'left',   'bottom'),   # above-right
        (-11,  11, 'right',  'bottom'),   # above-left
        ( 15,   0, 'left',   'center'),   # right
        (-15,   0, 'right',  'center'),   # left
        ( 10,  28, 'left',   'bottom'),   # far-above-right
        (-10,  28, 'right',  'bottom'),   # far-above-left
        ( 10, -28, 'left',   'top'),      # far-below-right
        (-10, -28, 'right',  'top'),      # far-below-left
    ]

    # Approximate label size in data coordinates for overlap checks.
    # A rough heuristic: ~28 data-units wide, ~12 tall (depends on zoom/DPI,
    # but close enough for penalty scoring).
    label_half_w = 28
    label_half_h = 12

    # A field is about 400 points wide and spans 2 * x_extent.
    scale = x_extent / 200.0

    placed = []  # list of (cx, cy) in data coords for placed labels

    # Fence-distance texts join the scoring as pre-placed labels, their
    # anchors shifted to the text's approximate center (ha shifts left-aligned
    # text right and right-aligned text left; va does the same up and down).
    obstacle_texts = []
    for obstacle in (extra_obstacles or []):
        va = 'bottom'
        if hasattr(obstacle, 'get_position'):
            obstacle_texts.append(obstacle)
            (ox, oy), ha = obstacle.get_position(), obstacle.get_ha()
            va = obstacle.get_va()
        else:
            ox, oy, ha = obstacle
        if ha == 'left':
            ox += label_half_w * 0.5
        elif ha == 'right':
            ox -= label_half_w * 0.5
        placed.append((ox, oy + label_half_h * (-0.5 if va == 'top' else 0.5)))

    # Pixel pass. The scoring above works in approximate data units, which is
    # enough to steer a label but cannot tell whether the drawn text actually
    # lands on something: the same offset is a clean gap at one zoom and an
    # overprint at another. So rank the candidates by score, then walk them in
    # that order measuring the real bbox, and take the first that touches
    # nothing. A name with no clean spot is dropped — a missing name beats an
    # unreadable one.
    renderer = _measuring_renderer(ax.figure)
    taken = [_padded_box(t.get_window_extent(renderer=renderer))
             for t in obstacle_texts] if renderer else []
    lines = []                   # from the names placed so far to their dots

    def on_screen(x, y):
        return ax.transData.transform((x, y))

    (left, bottom), (right, top) = (on_screen(-x_extent, ax.get_ylim()[0]),
                                    on_screen(x_extent, axis_limit))
    dots = [(*on_screen(b['x'], b['y']),
             _dot_radius(b['xbases']) * ax.figure.dpi / 72) for b in team_bbs]

    for bb in top_bbs:
        bx, by = bb['x'], bb['y']
        own_dot = next(dot for b, dot in zip(team_bbs, dots) if b is bb)
        must_clear = [dot for b, dot in zip(team_bbs, dots)
                      if b is bb or _bases_step(b['xbases']) >= 1]
        scores = {}

        for dx_pt, dy_pt, ha, va in _CANDIDATES:
            # Convert point offset to approximate data-coord offset.
            cx = bx + dx_pt * scale
            cy = by + dy_pt * scale

            score = 0.0

            # --- Overlap penalty (moderate) ---
            # Loosened from the original 200/40 weights so denser games
            # (10+ qualifying labels) place callouts even when no
            # collision-free position exists. Slight overlap is preferable
            # to silently dropping labels.
            for px, py in placed:
                dist = max(abs(cx - px) / label_half_w,
                           abs(cy - py) / label_half_h)
                if dist < 1.0:
                    score -= 90 * (1.0 - dist)
                elif dist < 1.6:
                    score -= 18 * (1.6 - dist)

            # --- Boundary penalty ---
            margin_x = x_extent * 0.05
            margin_y_top = axis_limit * 0.12  # extra heavy near subtitle
            margin_y_bot = 5  # bottom axis starts at -5

            if cx - label_half_w * 0.5 < -x_extent + margin_x:
                score -= 100
            if cx + label_half_w * 0.5 > x_extent - margin_x:
                score -= 100
            if cy + label_half_h > axis_limit - margin_y_top:
                score -= 150  # heavier near top (subtitle)
            if cy - label_half_h < -margin_y_bot:
                score -= 80

            # --- Distance penalty (mild, prefer closer) ---
            data_dist = ((cx - bx) ** 2 + (cy - by) ** 2) ** 0.5
            score -= data_dist * 0.3

            # --- Below bonus (natural reading) ---
            if dy_pt < 0:
                score += 10

            scores[(dx_pt, dy_pt, ha, va)] = score

        # The far spots come after all the near ones. Stable sort: equal scores
        # keep _CANDIDATES order, so a label with nothing near it lands on the
        # first candidate, as it always has.
        ranked = sorted(_CANDIDATES, key=lambda c: (abs(c[1]) > 20, -scores[c]))

        annotation = ax.annotate(
            bb['last_name'], (bx, by),
            textcoords='offset points', xytext=ranked[0][:2],
            fontsize=_SPRAY_TEXT, fontweight='bold',
            ha=ranked[0][2], va=ranked[0][3],
            color=PALETTE['text'], zorder=11,
            path_effects=[_HALO], annotation_clip=False,
        )

        chosen = second_best = None
        for dx_pt, dy_pt, ha, va in ranked:
            annotation.set_position((dx_pt, dy_pt))
            annotation.set_ha(ha)
            annotation.set_va(va)
            if renderer is None:          # no canvas to measure against
                chosen = (dx_pt, dy_pt, ha, va, None)
                break
            box = _padded_box(annotation.get_window_extent(renderer=renderer))
            inside = (box.x0 >= left and box.x1 <= right
                      and box.y0 >= bottom and box.y1 <= top)
            if (not inside
                    or any(box.overlaps(other) for other in taken)
                    or any(_covers_dot(box, dot) for dot in must_clear)):
                continue
            line = Path(_name_line(box, own_dot))
            if (any(line.intersects_bbox(other) for other in taken)
                    or any(other.intersects_bbox(box) for other in lines)):
                continue
            spot = (dx_pt, dy_pt, ha, va, box)
            if not any(_covers_dot(box, dot) or _crosses_dot(line.vertices, dot)
                       for dot in dots if dot is not own_dot):
                chosen = spot
                break
            second_best = second_best or spot

        chosen = chosen or second_best
        if chosen is None:
            annotation.remove()
            continue

        dx_pt, dy_pt, ha, va, box = chosen
        annotation.set_position((dx_pt, dy_pt))
        annotation.set_ha(ha)
        annotation.set_va(va)
        placed.append((bx + dx_pt * scale, by + dy_pt * scale))
        if box is not None:
            taken.append(box)
            lines.append(Path(_name_line(box, own_dot)))
            ax.plot(*ax.transData.inverted().transform(lines[-1].vertices).T,
                    color='#6F6F6F', linewidth=1.0, zorder=11)


def _parts_line(xbases, walks):
    """What a team's balls in play were worth, and its walks.

    One line, or two (split after "bases") when one is wider than a field.
    """
    count = len(xbases)
    parts = (f"{count} ball{'' if count == 1 else 's'} in play "
             f"worth {sum(xbases):.1f} bases",
             f"+ {walks} walk{'' if walks == 1 else 's'}/HBP")
    line = ' '.join(parts)
    fits = _line_ems(line) * _PARTS_TEXT / 72 <= _FIELD_W
    return line if fits else '\n'.join(parts)


def _draw_team_heading(ax, name, logo_name, parts):
    """The team's logo and name, and its parts line, centered above a field."""
    row = [TextArea(name, textprops=dict(
        fontsize=20, fontweight='bold', color=PALETTE['text'],
        fontfamily=heading_font()))]
    logo = _row_logo(logo_name)
    if logo is not None:
        row.insert(0, OffsetImage(logo, zoom=30 / logo.shape[0]))   # 30 pt tall
    heading = VPacker(align='center', pad=0, sep=3, children=[
        HPacker(children=row, align='center', pad=0, sep=8),
        TextArea(parts, textprops=dict(fontsize=_PARTS_TEXT, color=PALETTE['text'],
                                       multialignment='center'))])
    ax.add_artist(AnnotationBbox(heading, (0.5, 1), xybox=(0, 7),
                                 xycoords='axes fraction',
                                 boxcoords='offset points',
                                 box_alignment=(0.5, 0), frameon=False, pad=0))


def _draw_bases_legend(fig, y):
    """The five dots, as the fields draw them, in one row centered on ``y``."""
    def text(string, **font):
        return TextArea(string, textprops=dict(color=PALETTE['text'], **font))

    row = [text('Estimated bases', fontsize=14, fontweight='bold')]
    for label, color, size in zip(_STEP_LABELS, _step_colors(), _DOT_DIAMETERS):
        dot = DrawingArea(size, size)
        dot.add_artist(patches.Circle((size / 2, size / 2), size / 2, facecolor=color,
                                      edgecolor=darken(color, 0.45),
                                      linewidth=_DOT_EDGE))
        row.append(HPacker(children=[dot, text(label, fontsize=14)],
                           align='center', pad=0, sep=5))
    fig.add_artist(AnnotationBbox(
        HPacker(children=row, align='center', pad=0, sep=20), (0.5, y),
        xycoords='figure fraction', box_alignment=(0.5, 0.5), frameon=False, pad=0))


def _field_limits(balls, deepest_fence):
    """``(half_width, bottom, top)`` in plot units, shared by both fields.

    The foul lines, drawn to 48 ft past the deepest fence, fill the width.
    When a ball landed farther out than that, the limits widen a little at a
    time, in the same shape, until its whole dot is inside.
    """
    usual_top = deepest_fence + 12
    half = np.sqrt(0.5) * usual_top
    for _ in range(150):         # stops at about four times the usual size
        per_inch = 2 * half / _FIELD_W
        dots = [(abs(b['x']), b['y'], _dot_radius(b['xbases']) / 72 * per_inch)
                for b in balls]
        bottom = min([-5.0] + [y - r for _, y, r in dots])
        top = bottom + _FIELD_H * per_inch
        if top >= usual_top and all(x + r <= half and y + r <= top
                                    for x, y, r in dots):
            break
        half *= 1.01
    return half, bottom, top


def spray_chart(home_outcomes, away_outcomes,
                home_team, away_team,
                home_score, away_score,
                home_win_percentage, away_win_percentage, tie_percentage,
                mlb_team_logos, formatted_date,
                venue_name='default',
                images_dir="images",
                pipeline=None):
    """
    Where each team hit the ball and what the contact was worth, side by side.

    Each ball in play is a dot at its landing spot, on a field with the park's
    own fence. Its color and size come from its estimated bases, in five steps
    from an out to a home run, and the best-hit balls are drawn on top. Above
    each field are the team's logo, its name and one line with the parts, such
    as "25 balls in play worth 14.8 bases + 3 walks/HBP". A ball with no landing
    spot is left out of the dots, the count and the sum. Up to five hitters per
    team are named.

    Args:
        home_outcomes: List of home team outcome tuples
        away_outcomes: List of away team outcome tuples
        home_team: Home team short name
        away_team: Away team short name
        home_score: Home team actual score
        away_score: Away team actual score
        home_win_percentage: Home deserve-to-win %
        away_win_percentage: Away deserve-to-win %
        tie_percentage: Tie percentage
        mlb_team_logos: Not read; it stays in the signature for existing callers
        formatted_date: Date string for display
        venue_name: Stadium name for fence dimensions
        images_dir: Directory to save output
        pipeline: Pre-loaded model pipeline (loaded from disk if None)

    Returns:
        str: Path to saved image file
    """
    apply_base_style()

    if pipeline is None:
        pipeline = _get_model()

    percentages = _pcts(away_win_percentage, home_win_percentage, tie_percentage)

    home_logo_name = get_logo_team_name(home_team)
    away_logo_name = get_logo_team_name(away_team)
    home_display_name = get_display_team_name(home_team)
    away_display_name = get_display_team_name(away_team)

    # Process outcomes
    batted_balls = {'home': [], 'away': []}
    walk_counts = {'home': 0, 'away': 0}

    for team_key, team_outcomes in [('home', home_outcomes), ('away', away_outcomes)]:
        for outcome in team_outcomes:
            outcome_data = outcome[0] if isinstance(outcome, tuple) else outcome
            player_name = outcome[2] if isinstance(outcome, tuple) and len(outcome) > 2 else ''

            if isinstance(outcome_data, str) and outcome_data == 'walk':
                walk_counts[team_key] += 1
                continue

            if not isinstance(outcome_data, dict):
                continue

            coord_x = outcome_data.get('coord_x')
            coord_y = outcome_data.get('coord_y')
            if pd.isna(coord_x) or pd.isna(coord_y):
                continue

            # Spray angle from coordinates, measured from the calibrated
            # rendering vertex so home runs plot inside the foul lines
            spray_angle = calculate_spray_angle_calibrated(coord_x, coord_y)

            # Distance: use Statcast totalDistance (feet) when available; fall back to physics estimate
            launch_speed = outcome_data.get('launch_speed')
            launch_angle = outcome_data.get('launch_angle')
            total_distance = outcome_data.get('total_distance')
            if pd.notna(total_distance) and float(total_distance) > 0:
                distance_ft = float(total_distance)
            elif pd.notna(launch_speed) and pd.notna(launch_angle):
                distance_ft = calculate_landing_distance(launch_speed, launch_angle)
            else:
                continue                  # nothing says where it landed
            distance = distance_ft * FEET_TO_PLOT  # Convert to plot units

            outcome_data['venue_name'] = outcome_data.get('venue_name', venue_name)
            xbases = calculate_expected_bases_for_spray(outcome_data, pipeline)

            angle_rad = np.radians(90 - spray_angle)
            batted_balls[team_key].append({
                'x': distance * np.cos(angle_rad),
                'y': distance * np.sin(angle_rad),
                'xbases': xbases,
                # Surname for labeling top batted balls. Not split()[-1]:
                # that labels "Vladimir Guerrero Jr." as "Jr.".
                'last_name': surname(player_name),
            })

    fig = plt.figure(figsize=(_SPRAY_W, _SPRAY_H), dpi=150)
    try:
        fig.patch.set_facecolor(PALETTE['bg'])
        band_bottom = draw_game_header(
            fig, 'Who hit the ball better?',
            _result_lines(away_display_name, away_score,
                          home_display_name, home_score,
                          formatted_date, percentages),
            logo=_watermark_logo_rgba(), handle=WATERMARK_HANDLE,
            site=WATERMARK_SITE, width_in=_SPRAY_SAVED_W)

        dims = STADIUM_DIMENSIONS.get(venue_name, DEFAULT_STADIUM_DIMENSIONS)
        distances = [d for _, d in dims] if isinstance(dims, list) else dims.values()
        x_extent, y_bottom, y_top = _field_limits(
            batted_balls['away'] + batted_balls['home'],
            max(distances) * FEET_TO_PLOT)
        fills, sizes = _step_colors(), np.square(_DOT_DIAMETERS)
        parts = {team_key: _parts_line([b['xbases'] for b in balls],
                                       walk_counts[team_key])
                 for team_key, balls in batted_balls.items()}

        for i, (team_key, display_name, logo_name) in enumerate([
                ('away', away_display_name, away_logo_name),
                ('home', home_display_name, home_logo_name)]):
            ax = fig.add_axes([(_SPRAY_MARGIN + i * (_FIELD_W + _FIELD_GAP)) / _SPRAY_W,
                               _FIELD_BOTTOM / _SPRAY_H,
                               _FIELD_W / _SPRAY_W, _FIELD_H / _SPRAY_H], label='field')
            ax.set_xlim(-x_extent, x_extent)
            ax.set_ylim(y_bottom, y_top)
            ax.set_aspect('equal')
            ax.axis('off')
            fence_labels = draw_baseball_field(ax, venue_name,
                                               foul_line_length=x_extent * np.sqrt(2))

            # Weakest first, so a well-hit ball is never under an out.
            balls = sorted(batted_balls[team_key], key=lambda b: b['xbases'])
            steps = [_bases_step(b['xbases']) for b in balls]
            ax.scatter([b['x'] for b in balls], [b['y'] for b in balls],
                       s=[sizes[step] for step in steps],
                       c=[fills[step] for step in steps],
                       edgecolors=[darken(fills[step], 0.45) for step in steps],
                       linewidths=_DOT_EDGE, zorder=10)

            # After the limits, never before: the names are checked in pixels,
            # and pixels only mean anything once the axes knows its own scale.
            _place_spray_labels(ax, balls, x_extent, y_top,
                                min_xbases=1.0, max_labels=5, fallback_top=3,
                                extra_obstacles=fence_labels)
            _draw_team_heading(ax, display_name, logo_name, parts[team_key])

        # The legend sits halfway between the header and the team headings.
        headings_top = _FIELD_BOTTOM + _FIELD_H + _HEADING_H
        if any('\n' in line for line in parts.values()):
            headings_top += _PARTS_ROW_H
        _draw_bases_legend(fig, (band_bottom + headings_top / _SPRAY_H) / 2)

        fig.text(0.5, 0.12 / _SPRAY_H, 'Stadium dimensions are estimated for this visual',
                 fontsize=_SPRAY_TEXT, fontstyle='italic', color=PALETTE['text_muted'],
                 ha='center', va='bottom')

        filepath = _out_path(images_dir, away_display_name, home_display_name,
                             away_score, home_score, percentages, 'spray')

        finalize(fig, filepath, dpi=200, pad_inches=0.1)

        print(f"Saved spray chart: {filepath}")
        return filepath
    finally:
        plt.close(fig)
                    
def add_team_logos_to_table(ax, table, team_names, mlb_team_logos, df):
    """Add team logos to the table at the appropriate cell positions."""
    
    team_col = 1  # Team column index
    
    # Force a draw to ensure table is fully rendered
    ax.figure.canvas.draw()
    
    # Get renderer
    renderer = ax.figure.canvas.get_renderer()
    
    # Calculate positions for each team logo
    for row_idx, team_name in enumerate(team_names, start=1):
        try:
            # Get the cell for this team
            cell = table[(row_idx, team_col)]
            
            # Get cell position in display coordinates
            cell_bbox = cell.get_window_extent(renderer)
            
            # Calculate center of cell in display coordinates
            cell_center_display = [
                (cell_bbox.x0 + cell_bbox.x1) / 2,
                (cell_bbox.y0 + cell_bbox.y1) / 2
            ]
            
            # Transform to axes coordinates (0-1 range)
            inv_transform = ax.transAxes.inverted()
            cell_center_axes = inv_transform.transform([cell_center_display])[0]
            
            # Get team logo URL
            logo_url = get_team_logo(team_name, mlb_team_logos)
            
            if logo_url:
                # Get the logo image with smaller size for better fit
                logo_size = (40, 40)  # Matches the size the shipped table rendered at (via the old shared cache)
                img = getImage(logo_url, zoom=0.75, size=logo_size, alpha=1.0)  # Reduced zoom for smaller appearance
                
                if img:
                    # Create annotation box for the logo using axes coordinates
                    ab = AnnotationBbox(img, cell_center_axes,
                                      frameon=False,
                                      xycoords='axes fraction',
                                      box_alignment=(0.5, 0.5))
                    ax.add_artist(ab)
        except Exception as e:
            print(f"Error adding logo for {team_name} at row {row_idx}: {e}")
