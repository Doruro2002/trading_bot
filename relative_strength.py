"""
Cross-asset relative strength strategies — one per market, each using a
real, documented market relationship rather than single-symbol technicals.
This is qualitatively different information from the other 9 strategies:
none of them ever look at a SECOND symbol. These do.

Each function needs BOTH symbols' data for its market (passed in as
`data_by_symbol`, fetched once per cycle by the caller) — this is why the
main_*.py loops fetch all symbols up front now instead of one at a time.

Every result is tracked in prediction_tracker exactly like the other 9 —
same accuracy tracking, same significance testing, same dynamic weighting.
If this genuinely adds signal, the numbers will show it over time; if not,
it gets discounted like anything else that doesn't prove itself.
"""

from typing import Dict

import pandas as pd

import indicators
from agents import _base_result, _trade_levels


def _pct_return(df: pd.DataFrame, bars: int = 8) -> float:
    """Simple % return over the last N bars — used to compare momentum
    across two symbols on the same timeframe."""
    if len(df) < bars + 1:
        bars = len(df) - 1
    start = df["close"].iloc[-bars - 1]
    end = df["close"].iloc[-1]
    return (end - start) / start * 100 if start else 0.0


# ---------------------------------------------------------------------------
# FOREX: USD Relative Strength — EURUSD and GBPUSD moving together implies
# a genuine USD-driven move (more reliable); diverging implies pair-
# specific noise (less reliable, lower confidence).
# ---------------------------------------------------------------------------
def usd_relative_strength(symbol: str, data_by_symbol: Dict[str, Dict[str, pd.DataFrame]]) -> dict:
    other_symbol = "GBPUSD" if symbol == "EURUSD" else "EURUSD"
    if other_symbol not in data_by_symbol:
        return None  # only meaningful when both pairs are being tracked

    own_data = data_by_symbol[symbol]
    other_data = data_by_symbol[other_symbol]
    ltf = own_data["M15"]
    last_close = ltf["close"].iloc[-1]
    atr_val = indicators.atr(ltf).iloc[-1]

    own_return = _pct_return(ltf)
    other_return = _pct_return(other_data["M15"])

    same_direction = (own_return > 0) == (other_return > 0)
    facts = [
        f"{symbol} 8-bar return: {round(own_return, 3)}%",
        f"{other_symbol} 8-bar return: {round(other_return, 3)}%",
        f"Pairs moving together (USD-driven): {same_direction}",
    ]

    vote = "BUY" if own_return > 0 else "SELL"
    if same_direction and abs(own_return) > 0.02 and abs(other_return) > 0.02:
        confidence = 65  # both pairs confirm the same USD-driven move — real cross-confirmation
        facts.append("Both pairs confirm the same broad USD move — higher confidence")
    else:
        confidence = 25  # pairs disagree or move is too small — likely pair-specific noise
        facts.append("Pairs diverge or move is small — likely pair-specific noise, not broad USD move")

    levels = _trade_levels(last_close, atr_val, vote)
    return _base_result("USDRelativeStrength", vote, confidence, facts,
                         strategy="cross-pair USD relative strength", **levels)


# ---------------------------------------------------------------------------
# METALS: Gold/Silver Ratio Mean Reversion — a real metric commodities
# traders actually watch. When the ratio deviates far from its recent
# average, it tends to revert.
# ---------------------------------------------------------------------------
def gold_silver_ratio(symbol: str, data_by_symbol: Dict[str, Dict[str, pd.DataFrame]], lookback: int = 100) -> dict:
    if "XAUUSD" not in data_by_symbol or "XAGUSD" not in data_by_symbol:
        return None

    gold = data_by_symbol["XAUUSD"]["M15"]
    silver = data_by_symbol["XAGUSD"]["M15"]
    n = min(len(gold), len(silver), lookback)
    ratio_series = (gold["close"].iloc[-n:].values / silver["close"].iloc[-n:].values)

    import numpy as np
    current_ratio = ratio_series[-1]
    mean_ratio = ratio_series.mean()
    std_ratio = ratio_series.std()
    z = (current_ratio - mean_ratio) / std_ratio if std_ratio else 0

    own_data = data_by_symbol[symbol]
    ltf = own_data["M15"]
    last_close = ltf["close"].iloc[-1]
    atr_val = indicators.atr(ltf).iloc[-1]

    facts = [
        f"Gold/Silver ratio: {round(current_ratio, 2)} (100-bar mean: {round(mean_ratio, 2)}, z-score: {round(z, 2)})",
    ]

    # Ratio unusually HIGH -> gold expensive relative to silver -> expect
    # silver to catch up (BUY silver) / gold relatively weaker (SELL gold).
    # Ratio unusually LOW -> opposite.
    if abs(z) < 1.0:
        vote = "BUY" if indicators.trend_direction(ltf) != "down" else "SELL"
        confidence = 20
        facts.append("Ratio within normal range — no real mean-reversion signal right now")
    else:
        if symbol == "XAGUSD":
            vote = "BUY" if z > 0 else "SELL"
        else:  # XAUUSD
            vote = "SELL" if z > 0 else "BUY"
        confidence = min(70, 40 + abs(z) * 10)
        facts.append(f"Ratio {'unusually high' if z > 0 else 'unusually low'} — mean-reversion signal")

    levels = _trade_levels(last_close, atr_val, vote)
    return _base_result("GoldSilverRatio", vote, round(confidence), facts,
                         strategy="gold/silver ratio mean reversion", **levels)


# ---------------------------------------------------------------------------
# CRYPTO: BTC-ETH Lead-Lag — BTC typically leads, ETH follows with a lag.
# When BTC has moved and ETH hasn't caught up, that's real lead-lag signal.
# ---------------------------------------------------------------------------
def btc_eth_lead_lag(symbol: str, data_by_symbol: Dict[str, Dict[str, pd.DataFrame]]) -> dict:
    if "BTC/USDT" not in data_by_symbol or "ETH/USDT" not in data_by_symbol:
        return None

    btc_return = _pct_return(data_by_symbol["BTC/USDT"]["M15"])
    eth_return = _pct_return(data_by_symbol["ETH/USDT"]["M15"])

    own_data = data_by_symbol[symbol]
    ltf = own_data["M15"]
    last_close = ltf["close"].iloc[-1]
    atr_val = indicators.atr(ltf).iloc[-1]

    facts = [
        f"BTC/USDT 8-bar return: {round(btc_return, 3)}%",
        f"ETH/USDT 8-bar return: {round(eth_return, 3)}%",
    ]

    if symbol == "ETH/USDT":
        # ETH lagging behind a real BTC move -> expect ETH to catch up in BTC's direction
        lag_gap = btc_return - eth_return
        if abs(btc_return) > 0.05 and abs(lag_gap) > 0.03:
            vote = "BUY" if btc_return > 0 else "SELL"
            confidence = min(65, 35 + abs(lag_gap) * 15)
            facts.append(f"ETH lagging BTC's move by {round(lag_gap, 3)}pp — expect catch-up")
        else:
            vote = "BUY" if eth_return > 0 else "SELL"
            confidence = 20
            facts.append("No clear BTC lead / ETH lag gap right now")
    else:  # BTC/USDT — use ETH confirmation as a signal-quality check
        confirmed = (btc_return > 0) == (eth_return > 0)
        vote = "BUY" if btc_return > 0 else "SELL"
        confidence = 60 if confirmed and abs(btc_return) > 0.05 else 20
        facts.append(f"Broader crypto market {'confirms' if confirmed else 'does not confirm'} BTC's move")

    levels = _trade_levels(last_close, atr_val, vote)
    return _base_result("BTCETHLeadLag", vote, round(confidence), facts,
                         strategy="BTC-ETH lead-lag relative strength", **levels)
