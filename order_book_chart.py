"""
Live visual depth chart for a crypto order book — the classic "Level 2"
visualization: cumulative bid/ask size plotted against price, so walls
show up as visible steps/cliffs in the chart.

Run:
    python order_book_chart.py
    python order_book_chart.py --symbol ETH/USDT --exchange binance

Requires a display (works fine on your Windows desktop). If you're
running this over SSH/headless, use order_book_viewer.py (terminal
version) instead.
"""

import argparse

try:
    import ccxt
except ImportError:
    ccxt = None

import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np

BG_COLOR = "#131722"
GRID_COLOR = "#2a2e39"
TEXT_COLOR = "#d1d4dc"
BID_COLOR = "#26a69a"
ASK_COLOR = "#ef5350"


def build_depth_arrays(book: dict, levels: int):
    bids = sorted(book["bids"][:levels], key=lambda x: -x[0])  # highest first
    asks = sorted(book["asks"][:levels], key=lambda x: x[0])   # lowest first

    bid_prices = [b[0] for b in bids]
    bid_cum = np.cumsum([b[1] for b in bids])

    ask_prices = [a[0] for a in asks]
    ask_cum = np.cumsum([a[1] for a in asks])

    return bid_prices, bid_cum, ask_prices, ask_cum


def make_animator(exchange, symbol: str, levels: int):
    fig, ax = plt.subplots(figsize=(10, 6), dpi=110)
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    def update(frame):
        ax.clear()
        ax.set_facecolor(BG_COLOR)
        try:
            book = exchange.fetch_order_book(symbol, limit=levels)
        except Exception as e:
            ax.set_title(f"Fetch error: {e}", color=ASK_COLOR, fontsize=10)
            return

        bid_prices, bid_cum, ask_prices, ask_cum = build_depth_arrays(book, levels)

        if bid_prices:
            ax.fill_between(bid_prices, bid_cum, step="pre", color=BID_COLOR, alpha=0.35)
            ax.plot(bid_prices, bid_cum, color=BID_COLOR, linewidth=1.5)
        if ask_prices:
            ax.fill_between(ask_prices, ask_cum, step="pre", color=ASK_COLOR, alpha=0.35)
            ax.plot(ask_prices, ask_cum, color=ASK_COLOR, linewidth=1.5)

        best_bid = bid_prices[0] if bid_prices else 0
        best_ask = ask_prices[0] if ask_prices else 0
        ax.set_title(f"{symbol} — Live Depth Chart  |  Bid {best_bid:,.2f} / Ask {best_ask:,.2f}",
                     color=TEXT_COLOR, fontsize=12, fontweight="bold")
        ax.set_xlabel("Price", color=TEXT_COLOR, fontsize=9)
        ax.set_ylabel("Cumulative Size", color=TEXT_COLOR, fontsize=9)
        ax.grid(True, color=GRID_COLOR, linewidth=0.6, alpha=0.6)
        ax.tick_params(colors=TEXT_COLOR, labelsize=8)
        for spine in ax.spines.values():
            spine.set_color(GRID_COLOR)

    return fig, update


def main():
    parser = argparse.ArgumentParser(description="Live crypto order book depth chart")
    parser.add_argument("--symbol", default="BTC/USDT")
    parser.add_argument("--exchange", default="binance")
    parser.add_argument("--levels", type=int, default=25)
    parser.add_argument("--refresh_ms", type=int, default=2000, help="Refresh interval in milliseconds")
    args = parser.parse_args()

    if ccxt is None:
        print("ccxt not installed. Run: pip install ccxt")
        return

    exchange_class = getattr(ccxt, args.exchange)
    exchange = exchange_class({"enableRateLimit": True})

    fig, update = make_animator(exchange, args.symbol, args.levels)
    ani = animation.FuncAnimation(fig, update, interval=args.refresh_ms)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
