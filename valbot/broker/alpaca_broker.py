"""Alpaca broker: limit DAY orders for single option contracts.

Safety: paper by default. `make_trading_client` is the only place a TradingClient is
built. It reads the keys from settings.secrets (never from code), refuses missing keys,
and builds a live client (paper=False) only when trading.mode is "live" AND
assert_live_allowed passed (ALPACA_PAPER=false plus the typed confirmation). Any other
mode builds a paper client, even when ALPACA_PAPER=false (a mismatch fails closed to
paper)."""
from __future__ import annotations

import logging
from typing import Callable

from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, PositionIntent, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import GetOrdersRequest, LimitOrderRequest

from valbot.broker.base import Account, round_to_tick
from valbot.config import Settings
from valbot.orders import Fill, OrderIntent
from valbot.risk import assert_live_allowed

log = logging.getLogger(__name__)

CLIENT_ORDER_PREFIX = "valbot-"
ORDERS_PAGE_LIMIT = 500   # most recent orders read per poll (Alpaca's maximum)


class MissingAlpacaKeys(ValueError):
    pass


def alpaca_keys(settings: Settings) -> tuple[str, str]:
    """(key, secret) from settings.secrets; raises when either is missing or blank."""
    key, secret = settings.secrets.alpaca_key, settings.secrets.alpaca_secret
    missing = [name for name, v in (("ALPACA_API_KEY", key), ("ALPACA_SECRET_KEY", secret))
               if not v]
    if missing:
        raise MissingAlpacaKeys(f"missing {', '.join(missing)}: set them in the environment "
                                "or .env (never in code or config)")
    return key, secret


def make_trading_client(settings: Settings,
                        input_fn: Callable[[str], str] = input) -> TradingClient:
    """The one gated constructor for TradingClient (see module docstring)."""
    key, secret = alpaca_keys(settings)
    live = settings.trading.mode == "live"
    if live:
        assert_live_allowed(settings, input_fn)  # raises LiveTradingRefused; nothing built yet
    elif settings.secrets.alpaca_paper is False:
        log.warning("ALPACA_PAPER=false but trading.mode is %r: using the PAPER account",
                    settings.trading.mode)
    return TradingClient(key, secret, paper=not live)


def client_order_id(intent: OrderIntent) -> str:
    return f"{CLIENT_ORDER_PREFIX}{intent.as_of:%Y%m%d}-{intent.id}"


def intent_id_from(client_id: str | None) -> int | None:
    """Intent id from a client order id made by client_order_id; None for other orders."""
    if not client_id or not client_id.startswith(CLIENT_ORDER_PREFIX):
        return None
    tail = client_id.rsplit("-", 1)[-1]
    return int(tail) if tail.isdigit() else None


def _num(v) -> float:
    return 0.0 if v is None else float(v)


class AlpacaBroker:
    def __init__(self, settings: Settings, *, recorded_qty: Callable[[int], int],
                 input_fn: Callable[[str], str] = input):
        """`recorded_qty(intent_id)` (required; pass Store.filled_qty) returns the filled
        quantity already recorded, so a restarted process never reports a fill twice."""
        self.settings = settings
        self.client = make_trading_client(settings, input_fn)
        self._recorded_qty = recorded_qty
        self._reported: dict[int, tuple[int, float]] = {}  # intent id -> (qty, avg price)

    def submit(self, intent: OrderIntent) -> str:
        if intent.id is None:
            raise ValueError("intent.id is required so fills link to an intent")
        req = LimitOrderRequest(
            symbol=intent.contract.symbol, qty=intent.qty,
            side=OrderSide.BUY if intent.side == "buy" else OrderSide.SELL,
            # the bot only buys to open and sells to close: Alpaca rejects a sell that
            # would open a short instead of shorting
            position_intent=(PositionIntent.BUY_TO_OPEN if intent.side == "buy"
                             else PositionIntent.SELL_TO_CLOSE),
            time_in_force=TimeInForce.DAY,
            limit_price=round_to_tick(intent.limit_price, intent.side),
            client_order_id=client_order_id(intent))
        return str(self.client.submit_order(req).id)

    def poll_fills(self) -> list[Fill]:
        """New filled quantity per valbot order since the last report, at the average
        price of that increment. Orders not placed by valbot are ignored."""
        orders = self.client.get_orders(GetOrdersRequest(status=QueryOrderStatus.ALL,
                                                         limit=ORDERS_PAGE_LIMIT))
        fills: list[Fill] = []
        for o in orders:
            iid = intent_id_from(o.client_order_id)
            if iid is None:
                continue
            qty, avg = int(_num(o.filled_qty)), _num(o.filled_avg_price)
            prev_qty, prev_avg = self._reported.get(iid, (0, 0.0))
            recorded = int(self._recorded_qty(iid))
            if recorded > prev_qty:  # recorded by an earlier process: price unknown
                prev_qty, prev_avg = recorded, avg
            new = qty - prev_qty
            if new <= 0:
                continue
            price = (qty * avg - prev_qty * prev_avg) / new
            fills.append(Fill(iid, new, price))
            self._reported[iid] = (qty, avg)
        return fills

    def _open_bot_orders(self) -> list:
        orders = self.client.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN,
                                                         limit=ORDERS_PAGE_LIMIT))
        return [o for o in orders if intent_id_from(o.client_order_id) is not None]

    def open_intent_ids(self) -> set[int]:
        """Intent ids of the bot's orders still working at Alpaca."""
        return {intent_id_from(o.client_order_id) for o in self._open_bot_orders()}

    def cancel_open(self) -> None:
        """Cancels the bot's open orders only; other orders on the account are left alone."""
        for o in self._open_bot_orders():
            try:
                self.client.cancel_order_by_id(o.id)
            except Exception as exc:  # e.g. filled meanwhile; keep cancelling the rest
                log.warning("cancel of order %s (%s) failed: %s", o.id, o.client_order_id, exc)

    def account(self) -> Account:
        a = self.client.get_account()
        return Account(equity=_num(a.equity), cash=_num(a.cash),
                       open_equity=None if a.last_equity is None else float(a.last_equity))
