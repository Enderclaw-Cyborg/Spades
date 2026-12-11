"""Template tests. Every composed example inherits these and must pass them in CI.

They encode what every submittable repo should satisfy: the manifest parses and names a
loadable, instantiable agent class with the required interface, and that agent can actually
drive a few steps of the synced environment headlessly. They pass on the bare template because
it ships a small working starting agent, so a fresh clone is green out of the box; they keep
gating composed examples in CI and a student's own edits locally.
"""

from __future__ import annotations

import json
from pathlib import Path

from agent import Agent, estimate_bid
from sandbox.cards import make_card
from sandbox.env import META, make_env
from sandbox.harness.environment import resolve_parameters
from sandbox.play import load_agent, play_episode

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_manifest_parses_and_names_a_loadable_class():
    manifest = json.loads((REPO_ROOT / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest) == {"entry_point", "class_name", "template_version"}
    assert isinstance(manifest["template_version"], int)
    agent = load_agent(REPO_ROOT)
    assert agent is not None


def test_three_step_headless_episode_runs():
    agent = load_agent(REPO_ROOT)
    env = make_env(resolve_parameters(META))
    try:
        score = play_episode(agent, env, seed=0, max_steps=3)
    finally:
        env.close()
    assert isinstance(score, float)


def test_bid_estimate_counts_winners_and_spade_length():
    hand = [
        make_card(0, 14),
        make_card(1, 13),
        make_card(2, 14),
        make_card(2, 13),
        make_card(2, 12),
        make_card(2, 5),
        make_card(2, 4),
    ]
    assert estimate_bid(hand) == 6

    low_hand = [make_card(suit, rank) for suit in range(4) for rank in (2, 3)]
    assert estimate_bid(low_hand) == 1

    nil_hand = [
        make_card(suit, rank)
        for suit, rank in (
            (0, 2), (0, 4), (0, 7),
            (1, 3), (1, 6),
            (2, 5),
            (3, 2), (3, 5), (3, 8), (3, 10),
        )
    ]
    assert estimate_bid(nil_hand) == 0


def test_agent_chat_sends_bid_and_contract_status_to_partner():
    agent = Agent()
    observation = {
        "action_mask": [0] * 52 + [1] * 14,
        "observation": {
            "player": 0,
            "partner_player": 2,
            "phase": 0,
            "hand": [make_card(0, 14), make_card(2, 2)],
            "bids": [14, 14, 14, 14],
            "team_scores": [0, 0],
            "current_trick": [],
            "last_trick": [],
            "last_trick_winner": 4,
            "trick_leader": 0,
            "led_suit": 4,
            "spades_broken": False,
            "tricks_won": [0, 0, 0, 0],
        },
    }

    agent.reset(0, observation)
    agent.act(observation)
    assert agent.chat([]) == [{"to": "player_2", "text": "Bid 1"}]


def test_nil_bid_leads_low_non_spade():
    agent = Agent()
    clubs_two = make_card(0, 2)
    hearts_ace = make_card(3, 14)
    spades_ace = make_card(2, 14)
    action_mask = [0] * 66
    action_mask[0] = 1
    action_mask[50] = 1
    action_mask[51] = 1
    observation = {
        "action_mask": action_mask,
        "observation": {
            "player": 0,
            "partner_player": 2,
            "phase": 1,
            "hand": [clubs_two, hearts_ace, spades_ace],
            "bids": [0, 1, 1, 1],
            "team_scores": [0, 0],
            "current_trick": [],
            "last_trick": [],
            "last_trick_winner": 4,
            "trick_leader": 0,
            "led_suit": 4,
            "spades_broken": False,
            "tricks_won": [0, 0, 0, 0],
        },
    }

    agent.reset(0, observation)
    assert agent.act(observation) == 0
