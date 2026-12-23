"""
The outs a home team never used, given back in the replays where it needs them.

A home team that wins without batting in its last turn, or on a walk-off, makes
fewer outs than the visitor. `simulator(..., home_unused_outs=n)` lets it bat
again from empty bases until `n` outs are made, in the replays where it is tied
or behind. These tests run on both engines: the scalar functions are the
reference and the vectorized ones must agree with them.
"""
import random
import warnings

import numpy as np
import pandas as pd
import pytest

from Simulator import game_simulator, vector_engine

SEED = 20260901

both_engines = pytest.mark.parametrize("scalar", [False, True], ids=["vector", "scalar"])


# --------------------------------------------------------------------------
# One extra turn at bat, against answers worked out by hand
# --------------------------------------------------------------------------

@pytest.fixture
def sure_homer(synthetic_ball):
    """(batted ball, probability cache) where that ball is a home run every time."""
    ball = synthetic_ball(105.0, 28.0, 120.0, 60.0, "R")
    return ball, {game_simulator._outcome_cache_key(ball): np.array([0.0, 0.0, 0.0, 0.0, 1.0])}


def _extra_turns(scalar, events, prob_cache, n_outs, turns):
    """Runs in each of `turns` extra turns at bat, from one engine's own function."""
    if scalar:
        random.seed(SEED)
        np.random.seed(SEED)
        return np.array([game_simulator.simulate_extra_outs(events, prob_cache, n_outs)
                         for _ in range(turns)])
    ev_code, cdf = vector_engine.translate_outcomes(
        events, prob_cache, game_simulator._outcome_cache_key)
    return vector_engine.simulate_extra_outs_vectorized(
        ev_code, cdf, game_simulator._get_transition_tables(), turns, n_outs,
        np.random.default_rng(SEED), game_simulator.MAX_EXTRA_EVENTS)


@both_engines
@pytest.mark.parametrize("n_outs", [1, 2, 3])
def test_a_coin_flip_between_homer_and_strikeout_scores_one_run_per_out(scalar, n_outs, sure_homer):
    """Even odds of a run or an out, so the runs before the nth out average n."""
    ball, prob_cache = sure_homer
    runs = _extra_turns(scalar, [ball, "strikeout"], prob_cache, n_outs, 20_000)
    assert abs(runs.mean() - n_outs) < 0.1


@both_engines
@pytest.mark.parametrize("n_outs", [1, 2, 3])
def test_a_team_that_only_strikes_out_never_scores(scalar, n_outs):
    assert (_extra_turns(scalar, ["strikeout"], {}, n_outs, 200) == 0).all()


@both_engines
def test_a_turn_that_never_makes_an_out_stops_at_the_cap_with_a_warning(scalar):
    """Three walks load the bases and each one after that forces in a run."""
    with pytest.warns(UserWarning, match="extra outs"):
        runs = _extra_turns(scalar, ["walk"], {}, 1, 3)
    assert (runs == game_simulator.MAX_EXTRA_EVENTS - 3).all()


@both_engines
def test_a_team_with_no_events_adds_nothing(scalar):
    assert (_extra_turns(scalar, [], {}, 3, 5) == 0).all()


@both_engines
def test_a_batted_ball_without_probabilities_is_skipped(scalar, sure_homer):
    ball, _ = sure_homer
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert (_extra_turns(scalar, [ball, "strikeout"], {}, 3, 200) == 0).all()


# --------------------------------------------------------------------------
# simulator(..., home_unused_outs=n)
# --------------------------------------------------------------------------

N_SIMS_EXACT = 600          # same seed, same arrays: a big n buys nothing
N_SIMS = 4_000
MEAN_RUNS_TOLERANCE = 0.25          # tests/test_engine_parity.py uses these two
WIN_PROBABILITY_TOLERANCE = 4.0     # and says why they are statistical


@pytest.fixture(scope="module")
def play(request):
    """play(scalar, n_sims, **kwargs): the synthetic game on one engine, always the same seed."""
    home, away = request.getfixturevalue("synthetic_outcomes")
    prob_cache = game_simulator._build_prob_cache(home + away)
    finished = {}

    def _play(scalar, n_sims, **kwargs):
        key = (scalar, n_sims, *((k, type(v), v) for k, v in kwargs.items()))
        if key not in finished:
            with pytest.MonkeyPatch.context() as mp:
                if scalar:
                    mp.setenv("DTW_SCALAR_SIM", "1")
                else:
                    mp.delenv("DTW_SCALAR_SIM", raising=False)
                finished[key] = game_simulator.simulator(
                    n_sims, home, away, prob_cache=prob_cache, seed=SEED, **kwargs)
        return finished[key]

    return _play


def _assert_same_result(first, second):
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])
    assert first[2:] == second[2:]


@both_engines
def test_zero_unused_outs_is_the_same_call_as_leaving_it_out(scalar, play):
    _assert_same_result(play(scalar, N_SIMS_EXACT, home_unused_outs=0), play(scalar, N_SIMS_EXACT))


@both_engines
@pytest.mark.parametrize("n_outs", [1, 2, 3])
def test_only_a_home_team_that_is_tied_or_behind_bats_again(scalar, n_outs, play):
    plain_home, plain_away, *_ = play(scalar, N_SIMS_EXACT)
    home, away, *_ = play(scalar, N_SIMS_EXACT, home_unused_outs=n_outs)
    np.testing.assert_array_equal(away, plain_away)
    ahead = plain_home > plain_away
    np.testing.assert_array_equal(home[ahead], plain_home[ahead])
    assert (home >= plain_home).all()
    # Tied and trailing replays both get the turn, so both kinds must gain somewhere.
    assert (home > plain_home)[plain_home == plain_away].any()
    assert (home > plain_home)[plain_home < plain_away].any()


@both_engines
def test_each_out_given_back_adds_runs(scalar, play):
    plain_home, plain_away, *_ = play(scalar, N_SIMS)
    needy = plain_home <= plain_away
    one, two, three = ((play(scalar, N_SIMS, home_unused_outs=n)[0] - plain_home)[needy].mean()
                       for n in (1, 2, 3))
    assert 0 < one < two < three


@both_engines
def test_the_percentages_describe_the_returned_runs(scalar, play):
    home, away, home_pct, away_pct, tie_pct = play(scalar, N_SIMS_EXACT, home_unused_outs=3)
    assert home_pct == pytest.approx(100 * (home > away).mean())
    assert away_pct == pytest.approx(100 * (home < away).mean())
    assert tie_pct == pytest.approx(100 * (home == away).mean())


@pytest.mark.parametrize("n_outs", [1, 3])
def test_engines_agree_with_outs_given_back(n_outs, play):
    vector = play(False, N_SIMS, home_unused_outs=n_outs)
    scalar = play(True, N_SIMS, home_unused_outs=n_outs)
    assert abs(vector[0].mean() - scalar[0].mean()) < MEAN_RUNS_TOLERANCE
    for label, i in (("home_win", 2), ("away_win", 3), ("tie", 4)):
        assert abs(vector[i] - scalar[i]) < WIN_PROBABILITY_TOLERANCE, label


@pytest.mark.parametrize("n_outs", [1, 3])
@pytest.mark.parametrize("events", ["synthetic game", "baserunning only"])
def test_engines_agree_on_the_extra_turn_alone(events, n_outs, synthetic_outcomes):
    """A whole game's runs can hide a small gap in the extra turn, so compare the turn itself."""
    home, _ = synthetic_outcomes
    if events == "baserunning only":
        home = ["walk", "walk", "stolen_base", "pickoff", "strikeout"]
    prob_cache = game_simulator._build_prob_cache(home)
    vector = _extra_turns(False, home, prob_cache, n_outs, 20_000)
    scalar = _extra_turns(True, home, prob_cache, n_outs, 20_000)
    assert abs(vector.mean() - scalar.mean()) < 0.06
    assert abs((vector == 0).mean() - (scalar == 0).mean()) < 0.03


@both_engines
def test_the_extra_outs_use_the_home_teams_own_events(scalar, sure_homer, monkeypatch):
    """A home team that only strikes out stays at zero, whatever the visitor hits."""
    ball, prob_cache = sure_homer
    if scalar:
        monkeypatch.setenv("DTW_SCALAR_SIM", "1")
    else:
        monkeypatch.delenv("DTW_SCALAR_SIM", raising=False)
    home, *_ = game_simulator.simulator(
        50, ["strikeout"] * 3, [ball, "strikeout"], prob_cache=prob_cache, seed=SEED,
        home_unused_outs=3)
    assert (home == 0).all()


@both_engines
@pytest.mark.parametrize("bad", [4, -1, 1.5, 2.0, True, None], ids=repr)
def test_a_count_that_is_not_zero_to_three_is_refused(scalar, bad, play):
    with pytest.raises(ValueError, match="home_unused_outs"):
        play(scalar, N_SIMS_EXACT, home_unused_outs=bad)


@both_engines
def test_a_numpy_integer_works_like_an_int(scalar, play):
    _assert_same_result(play(scalar, N_SIMS_EXACT, home_unused_outs=np.int64(2)),
                        play(scalar, N_SIMS_EXACT, home_unused_outs=2))


# --------------------------------------------------------------------------
# count_home_unused_outs: reading the number from a game's plays
# --------------------------------------------------------------------------

def _plays(away_turns, home_turns, last_outs=3):
    """A play table with two events per half-inning, both in that half's last at-bat."""
    halves = [(inning, top) for inning in range(1, max(away_turns, home_turns) + 1)
              for top in (True, False) if inning <= (away_turns if top else home_turns)]
    rows = [{"atBatIndex": i, "inning": inning, "isTopInning": top,
             "outs": last_outs if i == len(halves) - 1 else 3}
            for i, (inning, top) in enumerate(halves) for _ in range(2)]
    return pd.DataFrame(rows, columns=["atBatIndex", "inning", "isTopInning", "outs"])


def _count(plays, home_score, away_score):
    outs = game_simulator.count_home_unused_outs(plays, home_score, away_score)
    assert type(outs) is int
    return outs


@pytest.fixture
def no_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


@pytest.mark.parametrize("name, plays, score, expected", [
    ("skipped ninth", _plays(9, 8), (4, 2), 3),
    ("walk-off with nobody out", _plays(9, 9, last_outs=0), (4, 3), 3),
    ("walk-off with one out", _plays(9, 9, last_outs=1), (4, 3), 2),
    ("walk-off with two outs", _plays(9, 9, last_outs=2), (4, 3), 1),
    ("eleventh-inning walk-off with one out", _plays(11, 11, last_outs=1), (6, 5), 2),
    ("home loss after nine full innings", _plays(9, 9), (2, 5), 0),
    ("one fewer home turn without a home win", _plays(6, 5), (3, 3), 0),
    ("home win batting last in six innings", _plays(6, 6, last_outs=1), (3, 2), 0),
    ("two fewer home turns", _plays(9, 7), (4, 2), 0),
    ("no plays", _plays(0, 0), (4, 2), 0),
    ("no inning column", _plays(9, 8).drop(columns="inning"), (4, 2), 0),
    ("no table", None, (4, 2), 0),
], ids=lambda value: value if isinstance(value, str) else "")
def test_unused_outs_by_kind_of_game(name, plays, score, expected, no_warnings):
    assert _count(plays, *score) == expected


@pytest.mark.parametrize("plays", [
    _plays(9, 9, last_outs=1).query("not (inning == 9 and isTopInning)").pipe(
        lambda t: pd.concat([t, pd.DataFrame([{"atBatIndex": 99, "inning": 9, "isTopInning": True,
                                               "outs": 1}])])),
    _plays(9, 9, last_outs=3),
    _plays(9, 9, last_outs=1).drop(columns="outs"),
    _plays(9, 9, last_outs=1).assign(outs=range(36)),
], ids=["ends in the top half", "three outs already made", "no outs column", "two answers for one play"])
def test_a_walk_off_that_cannot_be_read_warns_and_counts_zero(plays):
    with pytest.warns(UserWarning, match="last play"):
        assert _count(plays, 4, 3) == 0


@both_engines
def test_the_count_goes_straight_into_the_simulator(scalar, play):
    outs = _count(_plays(9, 9, last_outs=1), 4, 3)
    _assert_same_result(play(scalar, N_SIMS_EXACT, home_unused_outs=outs),
                        play(scalar, N_SIMS_EXACT, home_unused_outs=2))
