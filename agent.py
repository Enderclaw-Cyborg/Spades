"""Your agent.

The template ships with a working starting agent. This implementation estimates bids from the
hand and makes contract-aware play choices. Run ``python -m sandbox watch`` to watch it and
``python -m sandbox test`` to check it.

Spades in one paragraph: four players in two partnerships, you and the player across from you (player
``(you + 2) % 4``) are a team, against the other two. A hand has two phases. First everyone **bids**
the number of tricks they expect to take, an integer ``0..13`` where ``0`` is *nil* (a promise to
take none, worth a hundred points won or lost). Then thirteen **tricks** are played: follow the led
suit if you can, and you may not lead a spade until spades are "broken" (one has been played), unless
your hand is nothing but spades. A trick is won by the highest spade in it, or, if no spade was
played, the highest card of the led suit. Your team scores ten points per bid trick when it makes its
combined contract (plus one per overtrick "bag"), or loses ten per bid trick when it falls short.
``environment.md``, shipped alongside this file, walks through building this exact agent and then
goes deeper into the rules, the card encoding, and every observation field.

A card is a small object such as ``{"suit": 2, "rank": 14}``. Its rank is the value printed on
the card (``11=J, 12=Q, 13=K, 14=A``). Your ``act`` method returns a whole-number action, which
you get by calling ``cards.play(card)`` on whichever card object you chose, or ``cards.bid(n)``
on whichever bid you chose.

The only thing you may import from the sandbox is the ``sandbox.cards`` helper module, and only at
the top of this file. It reads the observation for you, so ``act`` works with card objects, bid
numbers, and lists instead of internal arrays. The server runs this exact class through the same
interface. The optional hooks (``learn`` and ``chat``) are detected by presence, so leave them
commented unless you use them. Episode state belongs in ``reset``; the constructor takes no
arguments.
"""

from sandbox.cards import (
    SPADES,
    SpadesObservation,
    beats_current_winner,
    bid,
    bids,
    hand_cards,
    is_bidding,
    legal_cards,
    led_suit,
    my_player,
    partner_player,
    play,
    rank_of,
    suit_of,
    trick_winner_so_far,
    tricks_won,
)


def estimate_bid(hand: list[dict[str, int]]) -> int:
    """Use the engine's robust high-card-and-length estimate."""
    spades = [card for card in hand if suit_of(card) == SPADES]
    if (
        not any(rank_of(card) >= 12 for card in hand)
        and len(spades) <= 1
        and not any(rank_of(card) >= 11 for card in spades)
    ):
        return 0

    estimate = 0
    estimate += sum(1 for card in spades if rank_of(card) >= 12)
    estimate += max(0, len(spades) - 3)
    for suit in (0, 1, 3):
        suited = [card for card in hand if suit_of(card) == suit]
        estimate += sum(1 for card in suited if rank_of(card) == 14)
        estimate += sum(
            1 for card in suited if rank_of(card) == 13 and len(suited) >= 2
        )
    return max(1, min(13, estimate))


def cards_that_win(observation: SpadesObservation, legal: list[dict[str, int]]) -> list[dict[str, int]]:
    return [card for card in legal if beats_current_winner(observation, card)]


def card_sort_key(card: dict[str, int]) -> tuple[int, int]:
    return (rank_of(card), suit_of(card))


class Agent:
    """A cautious high-card bidder with contract-aware trick play."""

    def reset(self, seed, observation) -> None:
        self.my_bid = 1
        self.partner_id = f"player_{partner_player(observation)}"
        self.last_chat_status = ""

    def act(self, observation: SpadesObservation) -> int:
        if is_bidding(observation):
            self.my_bid = estimate_bid(hand_cards(observation))
            self.last_chat_status = f"Bid {self.my_bid}"
            return bid(self.my_bid)

        legal = legal_cards(observation)
        if not legal:
            return bid(1)

        me = my_player(observation)
        partner = partner_player(observation)
        team = 0 if me in (0, 2) else 1
        partner_bids = bids(observation)
        partner_bid = partner_bids[partner] if partner_bids[partner] >= 0 else 0
        contract = self.my_bid + partner_bid

        won = tricks_won(observation)
        team_tricks = won[0] + won[2] if team == 0 else won[1] + won[3]
        tricks_needed = max(0, contract - team_tricks)

        winner = trick_winner_so_far(observation)
        partner_is_winning = winner is not None and winner[0] == partner
        own_bid = bids(observation)[me]

        if own_bid == 0:
            if led_suit(observation) is None:
                non_spades = [card for card in legal if suit_of(card) != SPADES]
                candidates = non_spades or legal
                chosen = min(candidates, key=card_sort_key)
            elif partner_is_winning:
                chosen = min(legal, key=card_sort_key)
            else:
                losing = [
                    card
                    for card in legal
                    if not beats_current_winner(observation, card)
                ]
                chosen = min(losing or legal, key=card_sort_key)

        elif led_suit(observation) is None:
            chosen = self._choose_lead(legal) if tricks_needed > 0 else min(legal, key=card_sort_key)
        elif partner_is_winning:
            chosen = min(legal, key=card_sort_key)
        elif tricks_needed > 0:
            winning = cards_that_win(observation, legal)
            chosen = min(winning, key=card_sort_key) if winning else min(legal, key=card_sort_key)
        else:
            losing = [card for card in legal if not beats_current_winner(observation, card)]
            chosen = min(losing or legal, key=card_sort_key)

        self.last_chat_status = (
            f"Need {tricks_needed} tricks" if tricks_needed > 0 else "Contract met"
        )
        return play(chosen)

    def _choose_lead(self, legal: list[dict[str, int]]) -> dict[str, int]:
        aces = [card for card in legal if rank_of(card) == 14]
        if aces:
            return min(aces, key=card_sort_key)
        kings = [card for card in legal if rank_of(card) == 13]
        if kings:
            return min(kings, key=card_sort_key)

        suits = {}
        for card in legal:
            suit = suit_of(card)
            suits[suit] = suits.get(suit, 0) + 1
        longest = max(suits, key=lambda suit: (suits[suit], -suit))
        candidates = [card for card in legal if suit_of(card) == longest]
        return max(candidates, key=card_sort_key)

    def chat(self, inbox: list[dict]) -> list[dict] | None:
        if not self.last_chat_status:
            return None
        return [{"to": self.partner_id, "text": self.last_chat_status}]
