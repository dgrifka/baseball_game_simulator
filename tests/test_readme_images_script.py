"""Documentation/make_readme_images.py: the pure helpers, no network.

The script itself needs the MLB Stats API; these tests pin the two
payload-shaping helpers so a schedule-format change or a renamed column breaks
here rather than halfway through a README regeneration.
"""
import importlib.util
import os

import pandas as pd
import pytest

_SCRIPT = os.path.join(os.path.dirname(__file__), os.pardir,
                       "Documentation", "make_readme_images.py")


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("make_readme_images", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _schedule():
    return {"dates": [{"games": [{
        "gamePk": 813024,
        "officialDate": "2025-11-01",
        "venue": {"name": "Rogers Centre", "id": 14},
        "teams": {
            "away": {"team": {"id": 119, "name": "Los Angeles Dodgers"}, "score": 5},
            "home": {"team": {"id": 141, "name": "Toronto Blue Jays"}, "score": 4},
        },
    }]}]}


def _teams():
    return pd.DataFrame({"team.id": [119, 141], "teamName": ["Dodgers", "Blue Jays"]})


def test_game_context_uses_short_names_scores_venue_and_date(mod):
    ctx = mod.game_context(_schedule(), _teams())
    assert ctx == {
        "home_team": "Blue Jays", "away_team": "Dodgers",
        "home_score": 4, "away_score": 5,
        "venue": "Rogers Centre", "formatted_date": "11/01/2025",
    }


def test_game_context_falls_back_to_full_name_for_unknown_club(mod):
    sched = _schedule()
    sched["dates"][0]["games"][0]["teams"]["away"]["team"] = {"id": 159, "name": "American League All-Stars"}
    ctx = mod.game_context(sched, _teams())
    assert ctx["away_team"] == "American League All-Stars"


def test_player_id_map_merges_batters_and_pitchers(mod):
    game_data = pd.DataFrame({
        "batter.fullName": ["Shohei Ohtani", "Shohei Ohtani", None],
        "batter.id": [660271, 660271, None],
        "pitcher.fullName": ["Shohei Ohtani", "Max Scherzer", "Max Scherzer"],
        "pitcher.id": [660271, 453286, 453286],
    })
    assert mod.player_id_map(game_data) == {"Shohei Ohtani": 660271, "Max Scherzer": 453286}


def test_player_id_map_tolerates_missing_columns(mod):
    assert mod.player_id_map(pd.DataFrame({"eventType": ["out"]})) == {}


def test_team_facts_counts_balls_bases_runs_and_strikeouts(mod):
    team_outcomes = [
        ({"launch_speed": 101.0}, "home_run", "A", "P"),
        ({"launch_speed": 95.0}, "out", "B", "P"),
        ({"launch_speed": 88.0}, "double", "A", "P"),
        ("strikeout", "out", "C", "P"),
        ("walk", "walk", "B", "P"),
        ("stolen_base", "stolen_base", "B", "P"),
    ]
    # The walk and the steal carry a base each and must not count as contact.
    estimated_bases = [3.5, 0.75, 1.25, 0, 1, 1]
    feed_plays = pd.DataFrame({
        "ab_num": [1, 2, 3, 4, 4, 5, 6],       # play 4 spans two pitches
        "eventType": ["home_run", "field_out", "double", "strikeout", "strikeout",
                      "walk", "strikeout_double_play"],
    })
    facts = mod.team_facts(team_outcomes, estimated_bases, [3, 9, 9, 10, 14],
                           feed_plays, replayed_at_bats=[1, 2, 3, 4, 5])
    assert facts == {
        "balls_in_play": 3, "estimated_bases": 5.5, "actual_bases": 6,
        "replays": 5, "most_common_runs": 9, "average_runs": 9.0,
        "replays_with_10_or_more": 2,
        "strikeouts_in_feed": 2, "strikeouts_replayed": 1,
    }


def test_team_facts_does_not_count_an_unmeasured_out_as_a_strikeout(mod):
    # outcomes() files a ball in play with no exit velocity under "strikeout".
    feed_plays = pd.DataFrame({"ab_num": [1, 2], "eventType": ["field_out", "strikeout"]})
    facts = mod.team_facts([("strikeout", "out", "A", "P"), ("strikeout", "out", "B", "P")],
                           [0, 0], [0, 0], feed_plays, replayed_at_bats=[1, 2])
    assert (facts["strikeouts_in_feed"], facts["strikeouts_replayed"]) == (1, 1)
    assert facts["balls_in_play"] == 0 and facts["estimated_bases"] == 0


def test_team_facts_rejects_bases_that_do_not_line_up(mod):
    feed_plays = pd.DataFrame({"ab_num": [], "eventType": []})
    with pytest.raises(ValueError, match="one value per outcome"):
        mod.team_facts([("walk", "walk", "A", "P")], [], [1], feed_plays, [])


def test_facts_lines_print_every_number(mod):
    lines = mod.facts_lines("Dodgers", {
        "balls_in_play": 3, "estimated_bases": 5.5, "actual_bases": 6,
        "replays": 10000, "most_common_runs": 9, "average_runs": 9.0,
        "replays_with_10_or_more": 4712,
        "strikeouts_in_feed": 2, "strikeouts_replayed": 1,
    })
    assert lines == [
        "Dodgers: 3 balls in play worth 5.50 estimated bases, got 6",
        "Dodgers: most common total 9 runs, average 9.00, "
        "10 or more in 4,712 of 10,000 replays",
        "Dodgers: 2 strikeouts in the feed, 1 in the replays",
    ]
