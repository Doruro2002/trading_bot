"""
Live Bitcoin order book viewer — terminal version. Free, public data, no
API key needed (order book depth is public market data on any real
exchange, same as everyone sees on the exchange's own website).

Run:
    python order_book_viewer.py
    python order_book_viewer.py --symbol ETH/USDT --exchange binance --levels 15

What you're looking at:
- Asks (sellers) on top, sorted so the LOWEST ask (best price to buy at)
  is closest to the middle.
- Bids (buyers) on bottom, sorted so the HIGHEST bid (best price to sell
  at) is closest to the middle.
- "Cumulative" = running total size from the middle outward — this is
  what a depth chart plots.
- 🧱 WALL marks a price level with unusually large size relative to the
  average on that side — exactly the "supply/demand zone" concept from
  your research: a big resting order cluster that can act as support or
  resistance until it's actually eaten through.
"""

import argparse
import os
import time

try:
    import ccxt
except ImportError:
    ccxt = None


def clear_screen():
    os.system("cls" if os.name == "nt" else "clear")


def fetch_book(exchange, symbol: str, levels: int):
    return exchange.fetch_order_book(symbol, limit=levels)


def detect_walls(levels: list, wall_multiplier: float = 2.5) -> set:
    """Flags price levels whose size is notably above the average for that
    side — a real, computed signal, not a guess."""
    if not levels:
        return set()
    sizes = [lvl[1] for lvl in levels]
    avg = sum(sizes) / len(sizes)
    return {i for i, lvl in enumerate(levels) if lvl[1] > avg * wall_multiplier}


def render(symbol: str, book: dict, levels: int):
    bids = book["bids"][:levels]
    asks = book["asks"][:levels]

    ask_walls = detect_walls(asks)
    bid_walls = detect_walls(bids)

    best_bid = bids[0][0] if bids else 0
    best_ask = asks[0][0] if asks else 0
    spread = best_ask - best_bid
    spread_pct = (spread / best_bid * 100) if best_bid else 0

    clear_screen()
    print(f"=== {symbol} Live Order Book ===  (updates every few seconds, Ctrl+C to stop)\n")
    print(f"Best Bid: {best_bid:,.2f}   Best Ask: {best_ask:,.2f}   Spread: {spread:,.2f} ({spread_pct:.4f}%)\n")

    print(f"{'ASKS (sellers)':>45}")
    print(f"{'Price':>14} {'Size':>12} {'Cumulative':>14}")
    cum = 0
    for i, (price, size) in enumerate(reversed(asks)):
        idx = len(asks) - 1 - i
        cum += size
        wall = " 🧱 WALL" if idx in ask_walls else ""
        print(f"{price:>14,.2f} {size:>12,.4f} {cum:>14,.4f}{wall}")

    print("-" * 60)
    print(f"{'>>> SPREAD <<<':^60}")
    print("-" * 60)

    cum = 0
    for i, (price, size) in enumerate(bids):
        cum += size
        wall = " 🧱 WALL" if i in bid_walls else ""
        print(f"{price:>14,.2f} {size:>12,.4f} {cum:>14,.4f}{wall}")
    print(f"{'BIDS (buyers)':>45}")

    if ask_walls or bid_walls:
        print(f"\n🧱 = unusually large resting order cluster — a real supply/demand zone candidate")


def main():
    parser = argparse.ArgumentParser(description="Live crypto order book viewer")
    parser.add_argument("--symbol", default="BTC/USDT", help="Trading pair (default BTC/USDT)")
    parser.add_argument("--exchange", default="binance", help="ccxt exchange id (default binance)")
    parser.add_argument("--levels", type=int, default=12, help="Price levels per side (default 12)")
    parser.add_argument("--refresh", type=float, default=2.0, help="Refresh interval in seconds (default 2)")
    args = parser.parse_args()

    if ccxt is None:
        print("ccxt not installed. Run: pip install ccxt")
        return

    exchange_class = getattr(ccxt, args.exchange)
    exchange = exchange_class({"enableRateLimit": True})

    print(f"Connecting to {args.exchange} for {args.symbol} order book...")
    try:
        while True:
            book = fetch_book(exchange, args.symbol, args.levels)
            render(args.symbol, book, args.levels)
            time.sleep(args.refresh)
    except KeyboardInterrupt:
        print("\nStopped.")
    except Exception as e:
        print(f"Error: {e}")
        if "451" in str(e) or "restricted" in str(e).lower():
            print(f"{args.exchange} may be geo-blocking your region. Try --exchange kraken or --exchange bybit instead.")


if __name__ == "__main__":
    main()
