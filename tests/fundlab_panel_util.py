"""Test helpers for the Fundamentals Lab -> Alpha Lab panel token (``src.fundamentals.lab.panelseal``).

``signed_panel`` mints a token the way the Fundamentals Lab does, from a statement book sealed IN THIS PROCESS (the stated limit of the token: same-process code can seal and sign; see
``test_same_process_seal_abuse_is_a_documented_limit_of_the_token_not_a_boundary``). It is a test device for the receiving side; the sending side is exercised through the Fundamentals Lab API itself."""

from __future__ import annotations

from src.fundamentals.lab import panelseal as PS
from src.fundamentals.lab.book import simulate_world
from src.webapp import integration_inputs as ii


def sealed_book(source: str = "platform"):
    book = simulate_world(6, 3, 1, 0, 2, 0.1, lag_jitter=0)
    return book.seal(source) if source != "simulated" else book


def signed_panel(df, source: str = "platform", factor: str = "roe", text: str | None = None, **kw) -> tuple[str, str]:
    """``(text, token)`` for the panel ``df`` as the Fundamentals Lab would sign it for a book of this provenance source."""
    book = sealed_book(source)
    text = text if text is not None else ii.panel_to_text(df)
    first, last = str(df.index[0].date()), str(df.index[-1].date())
    return text, PS.sign_panel(text, kw.pop("origin", PS.origin_of_source(book.source)), book.digest(), factor, first, last, **kw)
