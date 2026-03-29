#!/usr/bin/env python3
"""
HAWK ENGINE v16.1 — Unchanged from v16 (no modifications needed)
"""
import time
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple

import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

OI_SNAP_INTERVAL    = 180
OI_LOOKBACK_SNAPS   = 2
OI_DELTA_THRESHOLD  = 0.015
OI_PRICE_CONFIRM_PCT= 0.001

PCR_EXTREME_BULL    = 1.4
PCR_EXTREME_BEAR    = 0.75
PCR_SHIFT_TRIGGER   = 0.12

FUTURES_VWAP_MIN_SECS = 120
RSI_PERIOD          = 14
RSI_BULL_THRESHOLD  = 58
RSI_BEAR_THRESHOLD  = 42

STRIKES_AROUND_ATM  = 4
STRIKE_STEP         = 50

MIN_SIGNALS_REQUIRED = 8
MIN_SIGNALS_HIGH_VOL = 10
WARMUP_SNAPS        = 1
MIN_CANDLES_BEFORE_ENTRY = 15

SIGNAL_WEIGHTS = {
    "VWAP":        1.3,
    "RSI":         0.7,
    "MACD_HIST":   0.7,
    "BB_SQUEEZE":  0.8,
    "MAX_PAIN":    0.9,
    "ORB":         1.1,
    "MOMENTUM":    0.7,
    "ADX":         1.0,
    "BREAKOUT15":  1.1,
    "OPT_OI":      1.3,
    "PREM_VEL":    1.6,
    "STRUCTURE":   1.2,
    "SUPERTREND":  1.0,
    "MKT_OI":      1.0,
    "COI_PCR":     0.9,
    "VWAP_RETEST": 1.2,
    "PCP":         1.1,
    "AVWAP":       1.0,
}
WEIGHTED_VOTE_THRESHOLD = 5.8
WEIGHTED_CONVICTION_MIN = 0.58

CANDLE_INTERVAL_SEC = 60
CANDLE_5MIN_SEC     = 300
ATR_PERIOD          = 14
ATR_MULTIPLIER      = 1.5
ATR_HIGH_MULT       = 1.5

SIGNAL_FRESHNESS_SEC = 30.0
CONVICTION_STALE_TICKS = 900

MAX_HOLD_SECONDS    = 1800
NO_ENTRY_AFTER_MINS = 45

# ─────────────────────────────────────────────────────────────────────────────
# VIX REGIME
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class VIXRegime:
    LOW  = "LOW"
    MID  = "MID"
    HIGH = "HIGH"
    EXTREME = "EXTREME"

class VIXTracker:
    def __init__(self):
        self._vix_values: deque = deque(maxlen=100)
        self._last_vix: float = 18.0
        self._regime: str = VIXRegime.MID
        self._straddle_history: deque = deque(maxlen=50)

    def reset(self):
        self._vix_values.clear()
        self._last_vix = 18.0
        self._regime = VIXRegime.MID
        self._straddle_history.clear()

    def update(self, vix_value: float = 0.0, spot: float = 0.0,
               ce_ltp: float = 0.0, pe_ltp: float = 0.0):
        if vix_value > 0:
            self._last_vix = vix_value
        elif spot > 0 and ce_ltp > 0 and pe_ltp > 0:
            straddle_pct = (ce_ltp + pe_ltp) / spot
            self._straddle_history.append(straddle_pct)
            self._last_vix = straddle_pct * 1800
            self._last_vix = max(8, min(50, self._last_vix))

        self._vix_values.append(self._last_vix)
        v = self._last_vix
        if v < 14: self._regime = VIXRegime.LOW
        elif v < 20: self._regime = VIXRegime.MID
        elif v < 28: self._regime = VIXRegime.HIGH
        else: self._regime = VIXRegime.EXTREME

    @property
    def vix(self) -> float: return self._last_vix
    @property
    def regime(self) -> str: return self._regime

    def conviction_floor(self) -> float:
        floors = {VIXRegime.LOW:0.55, VIXRegime.MID:0.58, VIXRegime.HIGH:0.63, VIXRegime.EXTREME:0.70}
        return floors.get(self._regime, 0.58)

    def sl_multiplier(self) -> float:
        mults = {VIXRegime.LOW:0.85, VIXRegime.MID:1.0, VIXRegime.HIGH:1.3, VIXRegime.EXTREME:1.6}
        return mults.get(self._regime, 1.0)

    def min_signals_required(self) -> int:
        counts = {VIXRegime.LOW:7, VIXRegime.MID:8, VIXRegime.HIGH:9, VIXRegime.EXTREME:11}
        return counts.get(self._regime, 8)

    def weight_threshold(self) -> float:
        thresholds = {VIXRegime.LOW:5.2, VIXRegime.MID:5.8, VIXRegime.HIGH:6.5, VIXRegime.EXTREME:7.5}
        return thresholds.get(self._regime, 5.8)

    def is_vix_spike(self) -> bool:
        if len(self._vix_values) < 10: return False
        recent = list(self._vix_values)[-5:]
        older = list(self._vix_values)[-10:-5]
        if not older: return False
        avg_recent = sum(recent) / len(recent)
        avg_older = sum(older) / len(older)
        return avg_recent > avg_older * 1.25

# ─────────────────────────────────────────────────────────────────────────────
# DATA STRUCTURES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class OISnapshot:
    ts: float
    futures_price: float
    total_ce_oi: float
    total_pe_oi: float
    pcr: float
    max_ce_strike: float
    max_pe_strike: float
    ce_oi_by_strike: Dict[float, float]
    pe_oi_by_strike: Dict[float, float]
    atm: float

@dataclass
class SignalVote:
    name: str
    direction: str
    score: float
    reason: str
    ts: float = 0.0
    def __post_init__(self):
        if self.ts == 0.0:
            self.ts = time.monotonic()

@dataclass
class EngineResult:
    direction: str
    score: float
    votes_for: int
    vote_detail: List[str]
    entry_allowed: bool
    blocked_reason: str
    suggested_sl_pts: float
    suggested_sl_pct: float
    suggested_tgt_pts: float
    smart_money_bias: str
    reversal_warnings: List[str] = field(default_factory=list)
    vix_regime: str = "MID"
    entry_thesis: Dict = field(default_factory=dict)
    probability: float = 0.0

# ─────────────────────────────────────────────────────────────────────────────
# THESIS TRACKER
# ─────────────────────────────────────────────────────────────────────────────
class ThesisTracker:
    def __init__(self):
        self._thesis: Dict = {}
        self._active = False
    def reset(self):
        self._thesis = {}
        self._active = False
    def record_entry(self, signals, direction, vwap, structure_dir, supertrend_dir):
        self._thesis = {
            "direction": direction,
            "entry_vwap_side": "above" if direction == "CE" else "below",
            "entry_structure": structure_dir,
            "entry_supertrend": supertrend_dir,
            "agreeing_signals": [s.name for s in signals if s.direction == direction],
            "entry_ts": time.monotonic(),
        }
        self._active = True
    def check_thesis(self, signals, direction, fut_price, vwap):
        if not self._active:
            return True, 0, ""
        invalidations = 0
        reasons = []
        if direction == "CE" and fut_price < vwap * 0.9995:
            invalidations += 1; reasons.append("VWAP_CROSS")
        elif direction == "PE" and fut_price > vwap * 1.0005:
            invalidations += 1; reasons.append("VWAP_CROSS")
        original_agreeing = set(self._thesis.get("agreeing_signals", []))
        opposite = "PE" if direction == "CE" else "CE"
        flipped = 0
        for s in signals:
            if s.name in original_agreeing and s.direction == opposite:
                flipped += 1
        if flipped >= 3:
            invalidations += 1; reasons.append(f"SIGNALS_FLIPPED({flipped})")
        return invalidations == 0, invalidations, "|".join(reasons)
    @property
    def is_active(self): return self._active

# ─────────────────────────────────────────────────────────────────────────────
# CANDLE AGGREGATORS
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Candle:
    ts: float
    open: float
    high: float
    low: float
    close: float
    ticks: int = 1

class CandleAggregator:
    def __init__(self, interval_sec: float = CANDLE_INTERVAL_SEC, max_candles: int = 120):
        self._interval  = interval_sec
        self._candles: deque = deque(maxlen=max_candles)
        self._current: Optional[Candle] = None
        self._candle_start: float = 0.0
    def reset(self):
        self._candles.clear(); self._current = None; self._candle_start = 0.0
    def update(self, price: float) -> Optional[Candle]:
        now = time.monotonic()
        if self._current is None:
            self._current = Candle(ts=now, open=price, high=price, low=price, close=price, ticks=1)
            self._candle_start = now
            return None
        self._current.high  = max(self._current.high, price)
        self._current.low   = min(self._current.low, price)
        self._current.close = price
        self._current.ticks += 1
        if now - self._candle_start >= self._interval:
            completed = self._current
            self._candles.append(completed)
            self._current = Candle(ts=now, open=price, high=price, low=price, close=price, ticks=1)
            self._candle_start = now
            return completed
        return None
    @property
    def closed_candles(self) -> List[Candle]: return list(self._candles)
    @property
    def n_candles(self) -> int: return len(self._candles)
    @property
    def current(self) -> Optional[Candle]: return self._current

class FiveMinCandleAggregator:
    def __init__(self):
        self._buf: List[Candle] = []
        self._completed: deque = deque(maxlen=30)
        self._trend: str = "NEUTRAL"
        self._ema5: float = float('nan')
        self._ema10: float = float('nan')
    def reset(self):
        self._buf.clear(); self._completed.clear(); self._trend = "NEUTRAL"; self._ema5 = self._ema10 = float('nan')
    def on_1min_candle(self, candle: Candle) -> Optional[Candle]:
        self._buf.append(candle)
        if len(self._buf) >= 5:
            bar = Candle(
                ts=self._buf[0].ts,
                open=self._buf[0].open,
                high=max(c.high for c in self._buf),
                low=min(c.low for c in self._buf),
                close=self._buf[-1].close,
                ticks=sum(c.ticks for c in self._buf)
            )
            self._completed.append(bar)
            self._buf.clear()
            self._update_trend(bar)
            return bar
        return None
    def _update_trend(self, bar: Candle):
        a5 = 2 / (5 + 1); a10 = 2 / (10 + 1)
        c = bar.close
        if math.isnan(self._ema5):
            self._ema5 = self._ema10 = c
        else:
            self._ema5 = a5 * c + (1 - a5) * self._ema5
            self._ema10 = a10 * c + (1 - a10) * self._ema10
        if self._ema5 > self._ema10 * 1.0002: self._trend = "CE"
        elif self._ema5 < self._ema10 * 0.9998: self._trend = "PE"
        else: self._trend = "NEUTRAL"
    @property
    def trend(self) -> str: return self._trend
    @property
    def bars(self) -> List[Candle]: return list(self._completed)

# ─────────────────────────────────────────────────────────────────────────────
# ATR CALCULATOR
# ─────────────────────────────────────────────────────────────────────────────
class ATRCalculator:
    def __init__(self, period: int = ATR_PERIOD):
        self._period = period
        self._trs = deque(maxlen=period * 2)
        self._prev_close = float('nan')
        self.atr = float('nan')
        self._atr_history = deque(maxlen=60)
    def reset(self):
        self._trs.clear(); self._prev_close = float('nan'); self.atr = float('nan'); self._atr_history.clear()
    def on_candle(self, candle: Candle):
        if not math.isnan(self._prev_close):
            tr = max(candle.high - candle.low, abs(candle.high - self._prev_close), abs(candle.low - self._prev_close))
            self._trs.append(tr)
            if len(self._trs) >= self._period:
                self.atr = float(np.mean(list(self._trs)[-self._period:]))
                self._atr_history.append(self.atr)
        self._prev_close = candle.close
    def sl_points(self, vix_mult: float = 1.0) -> float:
        if math.isnan(self.atr): return 10.0
        return max(round(self.atr * ATR_MULTIPLIER * vix_mult, 1), 6.0)
    def sl_pct_of_premium(self, vix_mult: float = 1.0) -> float:
        base_pct = 0.15
        adjusted = base_pct * vix_mult
        return max(0.08, min(0.30, adjusted))
    def is_high_volatility(self) -> bool:
        if math.isnan(self.atr) or len(self._atr_history) < 5: return False
        median_atr = float(np.median(list(self._atr_history)))
        if median_atr <= 0: return False
        return self.atr > median_atr * ATR_HIGH_MULT
    def is_low_volatility(self) -> bool:
        if math.isnan(self.atr) or len(self._atr_history) < 10: return False
        median_atr = float(np.median(list(self._atr_history)))
        if median_atr <= 0: return False
        return self.atr < median_atr * 0.6

# ─────────────────────────────────────────────────────────────────────────────
# PRICE VELOCITY FILTER
# ─────────────────────────────────────────────────────────────────────────────
class PriceVelocityFilter:
    WINDOW = 20
    def __init__(self):
        self._prices: deque = deque(maxlen=self.WINDOW + 2)
        self._ts: deque = deque(maxlen=self.WINDOW + 2)
    def reset(self):
        self._prices.clear(); self._ts.clear()
    def update(self, price: float):
        self._prices.append(price); self._ts.append(time.monotonic())
    def velocity_confirms(self, direction: str) -> Tuple[bool, float]:
        if len(self._prices) < self.WINDOW:
            return True, 0.0
        prices = list(self._prices); ts = list(self._ts)
        dt = ts[-1] - ts[-self.WINDOW]
        if dt < 1.0:
            return True, 0.0
        vel = (prices[-1] - prices[-self.WINDOW]) / dt
        if direction == "CE":
            if vel < -0.5: return False, vel
            return True, vel
        elif direction == "PE":
            if vel > 0.5: return False, vel
            return True, vel
        return True, vel

# ─────────────────────────────────────────────────────────────────────────────
# UTILS
# ─────────────────────────────────────────────────────────────────────────────
def apply_freshness_decay(signals: List[SignalVote]) -> List[SignalVote]:
    now = time.monotonic(); result = []
    for s in signals:
        age = now - s.ts
        if age > SIGNAL_FRESHNESS_SEC and s.direction != "NEUTRAL":
            decay_factor = max(0.5, 1.0 - (age - SIGNAL_FRESHNESS_SEC) / 300.0)
            decayed = SignalVote(name=s.name, direction=s.direction, score=s.score * decay_factor, reason=f"{s.reason} [stale]", ts=s.ts)
            result.append(decayed)
        else:
            result.append(s)
    return result

class ConvictionTransitionDetector:
    def __init__(self):
        self._last_direction = "NEUTRAL"; self._sustained_ticks = 0; self._last_transition_tick = 0
        self._tick = 0; self._last_score = 0.0
    def reset(self):
        self._last_direction = "NEUTRAL"; self._sustained_ticks = 0; self._last_transition_tick = 0
        self._tick = 0; self._last_score = 0.0
    def soft_reset(self):
        self._last_transition_tick = self._tick; self._sustained_ticks = 0
    def check(self, direction: str, score: float) -> Tuple[bool, str]:
        self._tick += 1
        if direction != self._last_direction:
            self._last_direction = direction; self._sustained_ticks = 1; self._last_transition_tick = self._tick
            self._last_score = score
            return True, f"FRESH_transition"
        self._sustained_ticks += 1
        if score >= self._last_score + 0.05:
            self._last_transition_tick = self._tick; self._sustained_ticks = 1; self._last_score = score
            return True, f"RENEWED_score"
        self._last_score = max(self._last_score, score)
        ticks_since = self._tick - self._last_transition_tick
        if ticks_since > CONVICTION_STALE_TICKS: return False, f"STALE_{self._sustained_ticks}ticks"
        return True, f"recent_transition"

# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL 1: FUTURES PRICE vs TIME-WEIGHTED VWAP
# ─────────────────────────────────────────────────────────────────────────────
class FuturesVWAPSignal:
    def __init__(self):
        self._weighted_sum = 0.0
        self._total_time   = 0.0
        self._last_ts      = 0.0
        self._last_price   = 0.0
        self._session_start = 0.0
        self.vwap          = float('nan')

    def reset(self):
        self._weighted_sum = 0.0
        self._total_time   = 0.0
        self._last_ts      = 0.0
        self._last_price   = 0.0
        self._session_start = time.monotonic()
        self.vwap          = float('nan')

    def update(self, price: float) -> SignalVote:
        if price <= 0:
            return SignalVote("VWAP", "NEUTRAL", 0.0, "no_price")

        now = time.monotonic()

        if self._last_ts == 0.0:
            self._last_ts    = now
            self._last_price = price
            self._session_start = now
            return SignalVote("VWAP", "NEUTRAL", 0.0, "first_tick")

        dt = now - self._last_ts
        if dt > 60.0:
            dt = 60.0

        self._weighted_sum += self._last_price * dt
        self._total_time   += dt
        self._last_ts       = now
        self._last_price    = price

        session_age = now - self._session_start
        if session_age < FUTURES_VWAP_MIN_SECS or self._total_time < 30:
            return SignalVote("VWAP", "NEUTRAL", 0.0, f"warming({session_age:.0f}s)")

        self.vwap = self._weighted_sum / self._total_time
        dev = (price - self.vwap) / self.vwap

        if dev > 0.0004:
            score = min(0.5 + dev * 300, 0.95)
            return SignalVote("VWAP", "CE", score, f"fut>{self.vwap:.0f}({dev:+.3%})")
        elif dev < -0.0004:
            score = min(0.5 + abs(dev) * 300, 0.95)
            return SignalVote("VWAP", "PE", score, f"fut<{self.vwap:.0f}({dev:+.3%})")
        else:
            return SignalVote("VWAP", "NEUTRAL", 0.3, f"at_vwap({dev:+.4%})")

# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL 2: RSI ON 1-MINUTE CANDLE CLOSES
# ─────────────────────────────────────────────────────────────────────────────
class FuturesRSISignal:
    def __init__(self, period: int = RSI_PERIOD):
        self._period    = period
        self._closes: deque = deque(maxlen=period * 3)
        self._avg_gain  = 0.0
        self._avg_loss  = 0.0
        self._initialized = False
        self.rsi        = 50.0

    def reset(self):
        self._closes.clear()
        self._avg_gain  = 0.0
        self._avg_loss  = 0.0
        self._initialized = False
        self.rsi        = 50.0

    def on_candle(self, candle: Candle) -> SignalVote:
        self._closes.append(candle.close)

        if len(self._closes) < self._period + 1:
            return SignalVote("RSI", "NEUTRAL", 0.0, f"warming({len(self._closes)}/{self._period+1})")

        if not self._initialized:
            closes = list(self._closes)
            gains  = []
            losses = []
            for i in range(1, self._period + 1):
                delta = closes[i] - closes[i - 1]
                gains.append(max(delta, 0.0))
                losses.append(max(-delta, 0.0))
            self._avg_gain = sum(gains) / self._period
            self._avg_loss = sum(losses) / self._period
            self._initialized = True
        else:
            closes = list(self._closes)
            delta  = closes[-1] - closes[-2]
            gain   = max(delta, 0.0)
            loss   = max(-delta, 0.0)
            self._avg_gain = (self._avg_gain * (self._period - 1) + gain) / self._period
            self._avg_loss = (self._avg_loss * (self._period - 1) + loss) / self._period

        if self._avg_loss == 0:
            self.rsi = 100.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.rsi = 100.0 - (100.0 / (1.0 + rs))

        if self.rsi > RSI_BULL_THRESHOLD:
            score = min(0.4 + (self.rsi - RSI_BULL_THRESHOLD) / 40, 0.9)
            return SignalVote("RSI", "CE", score, f"RSI={self.rsi:.0f}>{RSI_BULL_THRESHOLD}")
        elif self.rsi < RSI_BEAR_THRESHOLD:
            score = min(0.4 + (RSI_BEAR_THRESHOLD - self.rsi) / 40, 0.9)
            return SignalVote("RSI", "PE", score, f"RSI={self.rsi:.0f}<{RSI_BEAR_THRESHOLD}")
        else:
            return SignalVote("RSI", "NEUTRAL", 0.3, f"RSI={self.rsi:.0f}")

    def current_vote(self) -> SignalVote:
        if self.rsi > RSI_BULL_THRESHOLD:
            score = min(0.4 + (self.rsi - RSI_BULL_THRESHOLD) / 40, 0.9)
            return SignalVote("RSI", "CE", score, f"RSI={self.rsi:.0f}>{RSI_BULL_THRESHOLD}")
        elif self.rsi < RSI_BEAR_THRESHOLD:
            score = min(0.4 + (RSI_BEAR_THRESHOLD - self.rsi) / 40, 0.9)
            return SignalVote("RSI", "PE", score, f"RSI={self.rsi:.0f}<{RSI_BEAR_THRESHOLD}")
        return SignalVote("RSI", "NEUTRAL", 0.3, f"RSI={self.rsi:.0f}")

# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL 3: FUTURES MOMENTUM (EMA CROSSOVER)
# ─────────────────────────────────────────────────────────────────────────────
class FuturesMomentumSignal:
    def __init__(self):
        self._ema9  = float('nan'); self._ema21 = float('nan')
        self._count = 0

    def reset(self):
        self._ema9  = float('nan'); self._ema21 = float('nan')
        self._count = 0

    def update(self, price: float) -> SignalVote:
        if price <= 0: return SignalVote("MOMENTUM", "NEUTRAL", 0.0, "no_price")
        a9  = 2 / (9  + 1); a21 = 2 / (21 + 1)
        if math.isnan(self._ema9):
            self._ema9 = self._ema21 = price
        else:
            self._ema9  = a9  * price + (1 - a9)  * self._ema9
            self._ema21 = a21 * price + (1 - a21) * self._ema21
        self._count += 1
        if self._count < 21: return SignalVote("MOMENTUM", "NEUTRAL", 0.0, f"warming({self._count})")

        fast_above = self._ema9 > self._ema21
        separation = abs(self._ema9 - self._ema21) / self._ema21

        if fast_above:
            score = min(0.4 + separation * 500, 0.9)
            return SignalVote("MOMENTUM", "CE", score, f"EMA9({self._ema9:.0f})>EMA21({self._ema21:.0f})")
        else:
            score = min(0.4 + separation * 500, 0.9)
            return SignalVote("MOMENTUM", "PE", score, f"EMA9({self._ema9:.0f})<EMA21({self._ema21:.0f})")

# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL 4: OPTIONS OI STRUCTURE
# ─────────────────────────────────────────────────────────────────────────────
class OptionsOIStructure:
    def __init__(self):
        self._snapshots: deque = deque(maxlen=10)
        self._last_snap_ts: float = 0.0
        self._last_result = SignalVote("OPT_OI", "NEUTRAL", 0.0, "cold")

    def reset(self):
        self._snapshots.clear(); self._last_snap_ts = 0.0
        self._last_result = SignalVote("OPT_OI", "NEUTRAL", 0.0, "cold")

    def update(self, snap) -> Tuple[SignalVote, str]:
        now = time.monotonic()
        if now - self._last_snap_ts < OI_SNAP_INTERVAL:
            return self._last_result, "UNCLEAR"

        self._last_snap_ts = now
        atm = snap.atm_strike
        calls = snap.call_strikes
        puts = snap.put_strikes
        total_ce = snap.total_call_oi
        total_pe = snap.total_put_oi

        if total_ce <= 0 or total_pe <= 0:
            return SignalVote("OPT_OI", "NEUTRAL", 0.0, "no_oi"), "UNCLEAR"

        pcr = total_pe / total_ce
        calls_d = {s: sd for s, sd in calls.items()}
        puts_d  = {s: sd for s, sd in puts.items()}
        max_ce_s  = max(calls_d, key=lambda s: calls_d[s].oi) if calls_d else atm
        max_pe_s  = max(puts_d,  key=lambda s: puts_d[s].oi)  if puts_d  else atm

        smart_money = self._detect_strategy(snap, atm, calls, puts, pcr)

        self._snapshots.append({'ts': now, 'pcr': pcr, 'fut': snap.spot, 'max_ce': max_ce_s, 'max_pe': max_pe_s})

        pcr_shift = 0.0; pcr_velocity = 0.0
        if len(self._snapshots) >= 2: pcr_shift = pcr - self._snapshots[-2]['pcr']
        if len(self._snapshots) >= 3:
            oldest = self._snapshots[0]
            dt_mins = (now - oldest['ts']) / 60.0
            if dt_mins > 0.5: pcr_velocity = (pcr - oldest['pcr']) / dt_mins

        fut = snap.spot
        above_ce_wall = fut > max_ce_s + STRIKE_STEP
        below_pe_wall = fut < max_pe_s - STRIKE_STEP

        velocity_boost = min(abs(pcr_velocity) * 0.5, 0.15)

        if pcr > PCR_EXTREME_BULL:
            score = min(0.5 + (pcr - PCR_EXTREME_BULL) * 1.5 + velocity_boost, 0.90)
            vote = SignalVote("OPT_OI", "CE", score, f"PCR={pcr:.2f}>{PCR_EXTREME_BULL} shift={pcr_shift:+.2f}")
        elif pcr < PCR_EXTREME_BEAR:
            score = min(0.5 + (PCR_EXTREME_BEAR - pcr) * 1.5 + velocity_boost, 0.90)
            vote = SignalVote("OPT_OI", "PE", score, f"PCR={pcr:.2f}<{PCR_EXTREME_BEAR} shift={pcr_shift:+.2f}")
        elif pcr_shift > PCR_SHIFT_TRIGGER:
            vote = SignalVote("OPT_OI", "PE", 0.55 + velocity_boost, f"PCR_rising_fast {pcr:.2f} shift={pcr_shift:+.2f}")
        elif pcr_shift < -PCR_SHIFT_TRIGGER:
            vote = SignalVote("OPT_OI", "CE", 0.55 + velocity_boost, f"PCR_falling_fast {pcr:.2f} shift={pcr_shift:+.2f}")
        elif above_ce_wall:
            vote = SignalVote("OPT_OI", "CE", 0.60, f"Broke_CE_wall@{max_ce_s:.0f} PCR={pcr:.2f}")
        elif below_pe_wall:
            vote = SignalVote("OPT_OI", "PE", 0.60, f"Broke_PE_wall@{max_pe_s:.0f} PCR={pcr:.2f}")
        else:
            vote = SignalVote("OPT_OI", "NEUTRAL", 0.25, f"PCR={pcr:.2f} neutral")

        self._last_result = vote
        return vote, smart_money

    def _detect_strategy(self, snap, atm, calls, puts, pcr) -> str:
        levels = range(-STRIKES_AROUND_ATM, STRIKES_AROUND_ATM + 1)
        ce_oi = {}; pe_oi = {}
        for o in levels:
            strike = atm + o * STRIKE_STEP
            c = calls.get(strike); p = puts.get(strike)
            ce_oi[o] = c.oi if c is not None else 0.0
            pe_oi[o] = p.oi if p is not None else 0.0

        total_ce = sum(ce_oi.values()) or 1
        total_pe = sum(pe_oi.values()) or 1
        ce_f = {k: v / total_ce for k, v in ce_oi.items()}
        pe_f = {k: v / total_pe for k, v in pe_oi.items()}

        ce_wings = ce_f.get(2, 0) + ce_f.get(3, 0)
        pe_wings = pe_f.get(-2, 0) + pe_f.get(-3, 0)
        wing_sym = 1 - abs(ce_wings - pe_wings) / max(ce_wings + pe_wings, 0.01)
        if (ce_wings + pe_wings) / 2 > 0.35 and wing_sym > 0.6: return "CONDOR"

        ce_atm = ce_f.get(0, 0); pe_atm = pe_f.get(0, 0)
        if ce_atm > 0.25 and pe_atm > 0.25 and abs(ce_atm - pe_atm) < 0.1: return "STRADDLE"
        if pcr > 1.2 and ce_f.get(0, 0) + ce_f.get(1, 0) > 0.4: return "BEAR_CALL_SPREAD"
        if pcr < 0.8 and pe_f.get(0, 0) + pe_f.get(-1, 0) > 0.4: return "BULL_PUT_SPREAD"
        return "UNCLEAR"

# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL 5: PREMIUM VELOCITY vs FUTURES VELOCITY
# ─────────────────────────────────────────────────────────────────────────────
class PremiumVsForwardSignal:
    WINDOW = 10

    def __init__(self):
        self._fut  = deque(maxlen=self.WINDOW + 2)
        self._ce   = deque(maxlen=self.WINDOW + 2)
        self._pe   = deque(maxlen=self.WINDOW + 2)
        self._ts   = deque(maxlen=self.WINDOW + 2)
        self._n    = 0

    def reset(self):
        self._fut.clear(); self._ce.clear(); self._pe.clear(); self._ts.clear()
        self._n = 0

    def update(self, futures: float, ce_ltp: float, pe_ltp: float) -> SignalVote:
        self._fut.append(futures)
        self._ce.append(ce_ltp  if ce_ltp  > 0 else float('nan'))
        self._pe.append(pe_ltp  if pe_ltp  > 0 else float('nan'))
        self._ts.append(time.monotonic())
        self._n += 1

        if self._n < self.WINDOW:
            return SignalVote("PREM_VEL", "NEUTRAL", 0.0, f"warm({self._n})")

        dt = self._ts[-1] - self._ts[-self.WINDOW]
        if dt < 0.2:
            return SignalVote("PREM_VEL", "NEUTRAL", 0.0, "dt_zero")

        f_arr = list(self._fut)[-self.WINDOW:]
        c_arr = [x for x in list(self._ce)[-self.WINDOW:] if not math.isnan(x)]
        p_arr = [x for x in list(self._pe)[-self.WINDOW:] if not math.isnan(x)]

        if len(c_arr) < 2 or len(p_arr) < 2:
            return SignalVote("PREM_VEL", "NEUTRAL", 0.0, "no_prem")

        f_vel_pts = (f_arr[-1] - f_arr[0]) / dt
        c_vel_pct = (c_arr[-1] - c_arr[0]) / c_arr[0] / dt if c_arr[0] > 0 else 0
        p_vel_pct = (p_arr[-1] - p_arr[0]) / p_arr[0] / dt if p_arr[0] > 0 else 0

        abs_c_vel = abs(c_vel_pct)
        abs_p_vel = abs(p_vel_pct)

        if f_vel_pts > 0.5:
            if c_vel_pct > 0 and abs_c_vel > (abs_p_vel * 1.5) and abs_c_vel > 0.001:
                score = min(0.65 + abs_c_vel * 80, 0.95)
                return SignalVote("PREM_VEL", "CE", score, f"ASYM_ACCEL: CE+{c_vel_pct:+.2%}/s > PE-{abs_p_vel:+.2%}/s")
            elif c_vel_pct > 0.0008:
                return SignalVote("PREM_VEL", "CE", 0.60, f"CE_confirmed c={c_vel_pct:+.2%}/s")

        elif f_vel_pts < -0.5:
            if p_vel_pct > 0 and abs_p_vel > (abs_c_vel * 1.5) and abs_p_vel > 0.001:
                score = min(0.65 + abs_p_vel * 80, 0.95)
                return SignalVote("PREM_VEL", "PE", score, f"ASYM_ACCEL: PE+{p_vel_pct:+.2%}/s > CE-{abs_c_vel:+.2%}/s")
            elif p_vel_pct > 0.0008:
                return SignalVote("PREM_VEL", "PE", 0.60, f"PE_confirmed p={p_vel_pct:+.2%}/s")

        return SignalVote("PREM_VEL", "NEUTRAL", 0.25, f"mixed c={c_vel_pct:+.3%} p={p_vel_pct:+.3%}")

# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL 6: VWAP RETEST BOUNCE
# ─────────────────────────────────────────────────────────────────────────────
class VWAPRetestSignal:
    TOUCH_THRESHOLD = 0.0003
    BOUNCE_MIN      = 0.0004
    MIN_TICKS_ABOVE = 5

    def __init__(self):
        self._vwap_ref: Optional[FuturesVWAPSignal] = None
        self._state     = "NEUTRAL"
        self._ticks_above = 0
        self._ticks_below = 0
        self._retest_vwap = float('nan')
        self._n         = 0

    def reset(self):
        self._state = "NEUTRAL"; self._ticks_above = 0; self._ticks_below = 0
        self._retest_vwap = float('nan'); self._n = 0

    def set_vwap_ref(self, vwap_signal: FuturesVWAPSignal):
        self._vwap_ref = vwap_signal

    def update(self, price: float) -> SignalVote:
        self._n += 1
        if self._vwap_ref is not None and not math.isnan(self._vwap_ref.vwap):
            vwap = self._vwap_ref.vwap
        else: return SignalVote("VWAP_RETEST", "NEUTRAL", 0.0, f"no_vwap({self._n})")

        if self._n < 30: return SignalVote("VWAP_RETEST", "NEUTRAL", 0.0, f"warm({self._n})")

        dev = (price - vwap) / vwap
        if dev > 0: self._ticks_above += 1; self._ticks_below  = 0
        else: self._ticks_below += 1; self._ticks_above  = 0

        if self._state == "NEUTRAL":
            if self._ticks_above >= self.MIN_TICKS_ABOVE: self._state = "BROKEN_ABOVE"
            elif self._ticks_below >= self.MIN_TICKS_ABOVE: self._state = "BROKEN_BELOW"

        elif self._state == "BROKEN_ABOVE":
            if abs(dev) <= self.TOUCH_THRESHOLD: self._state = "RETEST_UP"; self._retest_vwap = vwap
            elif dev < -self.BOUNCE_MIN: self._state = "BROKEN_BELOW"

        elif self._state == "BROKEN_BELOW":
            if abs(dev) <= self.TOUCH_THRESHOLD: self._state = "RETEST_DN"; self._retest_vwap = vwap
            elif dev > self.BOUNCE_MIN: self._state = "BROKEN_ABOVE"

        elif self._state == "RETEST_UP":
            if dev > self.BOUNCE_MIN:
                score = min(0.65 + dev * 300, 0.92)
                self._state = "BROKEN_ABOVE"
                return SignalVote("VWAP_RETEST", "CE", score, f"Bounce@{self._retest_vwap:.0f} dev={dev:+.3%}")
            elif dev < -self.BOUNCE_MIN * 2: self._state = "BROKEN_BELOW"

        elif self._state == "RETEST_DN":
            if dev < -self.BOUNCE_MIN:
                score = min(0.65 + abs(dev) * 300, 0.92)
                self._state = "BROKEN_BELOW"
                return SignalVote("VWAP_RETEST", "PE", score, f"Reject@{self._retest_vwap:.0f} dev={dev:+.3%}")
            elif dev > self.BOUNCE_MIN * 2: self._state = "BROKEN_ABOVE"

        return SignalVote("VWAP_RETEST", "NEUTRAL", 0.2, f"state={self._state} dev={dev:+.3%}")

# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL 7: MAX PAIN + OI WALL
# ─────────────────────────────────────────────────────────────────────────────
class MaxPainOIWall:
    def __init__(self):
        self._last_update = 0.0; self._last_result = SignalVote("MAX_PAIN", "NEUTRAL", 0.0, "cold")

    def reset(self):
        self._last_update = 0.0; self._last_result = SignalVote("MAX_PAIN", "NEUTRAL", 0.0, "cold")

    def update(self, snap) -> SignalVote:
        now = time.monotonic()
        if now - self._last_update < OI_SNAP_INTERVAL: return self._last_result
        self._last_update = now

        spot = snap.spot; atm = snap.atm_strike; calls = snap.call_strikes; puts = snap.put_strikes
        if not calls or not puts:
            self._last_result = SignalVote("MAX_PAIN", "NEUTRAL", 0.0, "no_data"); return self._last_result

        max_pain = self._calc_max_pain(calls, puts)
        calls_d = {s: sd for s, sd in calls.items()}; puts_d = {s: sd for s, sd in puts.items()}

        ce_wall = max(calls_d, key=lambda s: calls_d[s].oi) if calls_d else atm
        pe_wall = max(puts_d,  key=lambda s: puts_d[s].oi)  if puts_d  else atm

        dist_to_pain = spot - max_pain; dist_to_ce = ce_wall - spot; dist_to_pe = spot - pe_wall
        reason = f"MaxPain={max_pain:.0f} CE_wall={ce_wall:.0f} PE_wall={pe_wall:.0f}"

        if 0 < dist_to_pain < 200 and dist_to_ce > 0:
            score = min(0.50 + (200 - dist_to_pain) / 400, 0.80)
            self._last_result = SignalVote("MAX_PAIN", "CE", score, f"AbovePain+{dist_to_pain:.0f} BelowCEwall {reason}")
        elif -200 < dist_to_pain < 0 and dist_to_pe > 0:
            score = min(0.50 + (200 + dist_to_pain) / 400, 0.80)
            self._last_result = SignalVote("MAX_PAIN", "PE", score, f"BelowPain{dist_to_pain:.0f} AbovePEwall {reason}")
        elif abs(dist_to_pain) < 50:
            self._last_result = SignalVote("MAX_PAIN", "NEUTRAL", 0.2, f"AtMaxPain±{dist_to_pain:.0f} {reason}")
        else: self._last_result = SignalVote("MAX_PAIN", "NEUTRAL", 0.25, reason)
        return self._last_result

    @staticmethod
    def _calc_max_pain(calls, puts) -> float:
        all_strikes = set()
        for s, _ in calls.items(): all_strikes.add(s)
        for s, _ in puts.items():  all_strikes.add(s)
        if not all_strikes: return 0.0
        min_loss = float('inf'); max_pain = 0.0
        for expiry in sorted(all_strikes):
            total_loss = 0.0
            for strike, sd in calls.items():
                if expiry > strike: total_loss += (expiry - strike) * sd.oi
            for strike, sd in puts.items():
                if expiry < strike: total_loss += (strike - expiry) * sd.oi
            if total_loss < min_loss: min_loss = total_loss; max_pain = expiry
        return max_pain

# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL 8: FUTURES PRICE STRUCTURE
# ─────────────────────────────────────────────────────────────────────────────
class FuturesPriceStructure:
    PIVOT_WINDOW = 5; MIN_PIVOTS = 4

    def __init__(self):
        self._prices = deque(maxlen=50); self._highs = deque(maxlen=8); self._lows = deque(maxlen=8)
        self._n = 0; self._last_check = 0

    def reset(self):
        self._prices.clear(); self._highs.clear(); self._lows.clear(); self._n = 0; self._last_check = 0

    def update(self, price: float) -> SignalVote:
        self._prices.append(price); self._n += 1; self._last_check += 1
        if self._n < self.PIVOT_WINDOW * 2 + 2: return SignalVote("STRUCTURE", "NEUTRAL", 0.0, f"warm({self._n})")
        if self._last_check >= 3: self._last_check = 0; self._detect_pivots()

        if len(self._highs) < 2 or len(self._lows) < 2: return SignalVote("STRUCTURE", "NEUTRAL", 0.2, "collecting_pivots")
        highs = list(self._highs); lows = list(self._lows)
        hh = highs[-1] > highs[-2]; hl = lows[-1] > lows[-2]; lh = highs[-1] < highs[-2]; ll = lows[-1] < lows[-2]

        if hh and hl:
            strength = min((highs[-1] - highs[-2]) / highs[-2] * 500, 1.0)
            return SignalVote("STRUCTURE", "CE", min(0.55 + strength * 0.3, 0.88), f"HH+HL h={highs[-1]:.0f}>{highs[-2]:.0f}")
        elif lh and ll:
            strength = min((highs[-2] - highs[-1]) / highs[-2] * 500, 1.0)
            return SignalVote("STRUCTURE", "PE", min(0.55 + strength * 0.3, 0.88), f"LH+LL h={highs[-1]:.0f}<{highs[-2]:.0f}")
        elif lh and not ll and not hl: return SignalVote("STRUCTURE", "PE", 0.45, f"LH_only")
        elif hl and not hh and not lh: return SignalVote("STRUCTURE", "CE", 0.45, f"HL_only")
        return SignalVote("STRUCTURE", "NEUTRAL", 0.25, "range")

    def _detect_pivots(self):
        prices = list(self._prices); w = self.PIVOT_WINDOW
        if len(prices) < w * 2 + 1: return
        mid = len(prices) // 2
        window = prices[mid - w: mid + w + 1]
        if not window: return
        candidate = prices[mid]
        if candidate == max(window):
            if not self._highs or candidate != self._highs[-1]: self._highs.append(candidate)
        if candidate == min(window):
            if not self._lows or candidate != self._lows[-1]: self._lows.append(candidate)

# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL 9: MACD HISTOGRAM
# ─────────────────────────────────────────────────────────────────────────────
class MACDHistogramSignal:
    FAST = 12; SLOW = 26; SIG = 9

    def __init__(self):
        self._ema_fast = float('nan'); self._ema_slow = float('nan'); self._ema_sig = float('nan')
        self._n = 0; self.histogram = 0.0; self.macd_line = 0.0

    def reset(self):
        self._ema_fast = self._ema_slow = self._ema_sig = float('nan')
        self._n = 0; self.histogram = 0.0; self.macd_line = 0.0

    def on_candle(self, candle: Candle) -> SignalVote:
        c = candle.close
        af = 2 / (self.FAST + 1); as_ = 2 / (self.SLOW + 1); ag = 2 / (self.SIG + 1)
        if math.isnan(self._ema_fast):
            self._ema_fast = self._ema_slow = c; return SignalVote("MACD_HIST", "NEUTRAL", 0.0, "init")
        self._ema_fast = af * c + (1 - af) * self._ema_fast
        self._ema_slow = as_ * c + (1 - as_) * self._ema_slow
        self.macd_line = self._ema_fast - self._ema_slow
        if math.isnan(self._ema_sig): self._ema_sig = self.macd_line
        else: self._ema_sig = ag * self.macd_line + (1 - ag) * self._ema_sig

        self._n += 1
        if self._n < self.SLOW + 3: return SignalVote("MACD_HIST", "NEUTRAL", 0.0, f"warming")

        prev_hist = self.histogram
        self.histogram = self.macd_line - self._ema_sig
        rising = self.histogram > prev_hist

        if self.histogram > 0 and rising:
            return SignalVote("MACD_HIST", "CE", min(0.50 + abs(self.histogram) * 20, 0.90), f"hist={self.histogram:+.3f}↑")
        elif self.histogram < 0 and not rising:
            return SignalVote("MACD_HIST", "PE", min(0.50 + abs(self.histogram) * 20, 0.90), f"hist={self.histogram:+.3f}↓")
        elif self.histogram > 0: return SignalVote("MACD_HIST", "CE", 0.40, f"weakening_bull")
        elif self.histogram < 0: return SignalVote("MACD_HIST", "PE", 0.40, f"weakening_bear")
        return SignalVote("MACD_HIST", "NEUTRAL", 0.20, "hist~0")

    def current_vote(self) -> SignalVote:
        if self.histogram > 0: return SignalVote("MACD_HIST", "CE", 0.38, f"hist>0")
        elif self.histogram < 0: return SignalVote("MACD_HIST", "PE", 0.38, f"hist<0")
        return SignalVote("MACD_HIST", "NEUTRAL", 0.20, "hist=0")

# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL 10: SUPERTREND
# ─────────────────────────────────────────────────────────────────────────────
class SupertrendSignal:
    PERIOD = 10; MULT = 3.0
    def __init__(self):
        self._atr_buf = deque(maxlen=self.PERIOD); self._prev_close = float('nan')
        self._upper = float('nan'); self._lower = float('nan'); self._trend = 0
        self._st_line = float('nan'); self._n = 0; self._just_flipped = False

    def reset(self):
        self._atr_buf.clear(); self._prev_close = float('nan'); self._upper = self._lower = self._st_line = float('nan')
        self._trend = 0; self._n = 0; self._just_flipped = False

    def on_candle(self, candle: Candle) -> SignalVote:
        self._n += 1
        tr = candle.high - candle.low if math.isnan(self._prev_close) else max(candle.high - candle.low, abs(candle.high - self._prev_close), abs(candle.low - self._prev_close))
        self._atr_buf.append(tr)
        prev_close_for_bands = self._prev_close; self._prev_close = candle.close

        if self._n < self.PERIOD: return SignalVote("SUPERTREND", "NEUTRAL", 0.0, "warming")

        atr = float(np.mean(list(self._atr_buf)))
        hl2 = (candle.high + candle.low) / 2.0
        basic_upper = hl2 + self.MULT * atr; basic_lower = hl2 - self.MULT * atr

        if math.isnan(self._upper): self._upper = basic_upper; self._lower = basic_lower
        else:
            self._upper = basic_upper if basic_upper < self._upper or (not math.isnan(prev_close_for_bands) and prev_close_for_bands > self._upper) else self._upper
            self._lower = basic_lower if basic_lower > self._lower or (not math.isnan(prev_close_for_bands) and prev_close_for_bands < self._lower) else self._lower

        prev_trend = self._trend; close = candle.close
        if close > self._upper: self._trend = 1; self._st_line = self._lower
        elif close < self._lower: self._trend = -1; self._st_line = self._upper
        elif self._trend == 0:
            if close > hl2: self._trend = 1; self._st_line = self._lower
            else: self._trend = -1; self._st_line = self._upper

        self._just_flipped = (self._trend != prev_trend and prev_trend != 0)
        dist_pct = abs(close - self._st_line) / close if close > 0 else 0

        if self._trend == 1: return SignalVote("SUPERTREND", "CE", min(0.55 + dist_pct * 50 + (0.10 if self._just_flipped else 0), 0.92), f"ST_bull line={self._st_line:.0f}")
        elif self._trend == -1: return SignalVote("SUPERTREND", "PE", min(0.55 + dist_pct * 50 + (0.10 if self._just_flipped else 0), 0.92), f"ST_bear line={self._st_line:.0f}")
        return SignalVote("SUPERTREND", "NEUTRAL", 0.20, "ST_init")

    def current_vote(self) -> SignalVote:
        if self._trend == 1: return SignalVote("SUPERTREND", "CE", 0.50, f"ST_bull")
        elif self._trend == -1: return SignalVote("SUPERTREND", "PE", 0.50, f"ST_bear")
        return SignalVote("SUPERTREND", "NEUTRAL", 0.15, "ST_uninit")

    @property
    def direction(self) -> str:
        if self._trend == 1: return "CE"
        elif self._trend == -1: return "PE"
        return "NEUTRAL"

# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL 11: BOLLINGER SQUEEZE
# ─────────────────────────────────────────────────────────────────────────────
class BollingerSqueezeSignal:
    BB_PERIOD = 20; BB_MULT = 2.0; KC_MULT = 1.5
    def __init__(self):
        self._closes = deque(maxlen=self.BB_PERIOD); self._trs = deque(maxlen=self.BB_PERIOD)
        self._prev_close = float('nan'); self._in_squeeze = False
        self._fire_direction = "NEUTRAL"; self._fire_ticks = 0; self._n = 0

    def reset(self):
        self._closes.clear(); self._trs.clear(); self._prev_close = float('nan')
        self._in_squeeze = False; self._fire_direction = "NEUTRAL"; self._fire_ticks = 0; self._n = 0

    def on_candle(self, candle: Candle) -> SignalVote:
        self._n += 1; self._closes.append(candle.close)
        tr = candle.high - candle.low if math.isnan(self._prev_close) else max(candle.high - candle.low, abs(candle.high - self._prev_close), abs(candle.low - self._prev_close))
        self._trs.append(tr); self._prev_close = candle.close

        if self._n < self.BB_PERIOD: return SignalVote("BB_SQUEEZE", "NEUTRAL", 0.0, "warming")

        closes = list(self._closes); trs = list(self._trs)
        bb_mid = float(np.mean(closes)); bb_std = float(np.std(closes))
        bb_upper = bb_mid + self.BB_MULT * bb_std; bb_lower = bb_mid - self.BB_MULT * bb_std
        kc_atr  = float(np.mean(trs))
        kc_upper = bb_mid + self.KC_MULT * kc_atr; kc_lower = bb_mid - self.KC_MULT * kc_atr

        prev_squeeze = self._in_squeeze
        self._in_squeeze = (bb_upper < kc_upper) and (bb_lower > kc_lower)

        if prev_squeeze and not self._in_squeeze:
            self._fire_direction = "CE" if candle.close > bb_mid else "PE"
            self._fire_ticks = 3

        if self._fire_ticks > 0:
            self._fire_ticks -= 1
            return SignalVote("BB_SQUEEZE", self._fire_direction, 0.55 + (self._fire_ticks / 3.0) * 0.30, f"SQ_FIRE")

        if self._in_squeeze: return SignalVote("BB_SQUEEZE", "NEUTRAL", 0.15, f"SQ_ON")
        pct_b = (candle.close - bb_lower) / (bb_upper - bb_lower) if (bb_upper - bb_lower) > 0 else 0.5
        if pct_b > 0.75: return SignalVote("BB_SQUEEZE", "CE", 0.35, f"%B>0.75")
        elif pct_b < 0.25: return SignalVote("BB_SQUEEZE", "PE", 0.35, f"%B<0.25")
        return SignalVote("BB_SQUEEZE", "NEUTRAL", 0.15, "neutral")

    def current_vote(self) -> SignalVote:
        if self._fire_ticks > 0: return SignalVote("BB_SQUEEZE", self._fire_direction, 0.55, "SQ_FIRE(cached)")
        if self._in_squeeze: return SignalVote("BB_SQUEEZE", "NEUTRAL", 0.15, "SQ_ON(cached)")
        return SignalVote("BB_SQUEEZE", "NEUTRAL", 0.15, "no_squeeze")

# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL 12: ADX TREND FILTER
# ─────────────────────────────────────────────────────────────────────────────
class ADXTrendFilter:
    PERIOD = 14
    def __init__(self):
        self._highs = deque(maxlen=self.PERIOD + 1); self._lows = deque(maxlen=self.PERIOD + 1); self._closes = deque(maxlen=self.PERIOD + 1)
        self._tr_buf = deque(maxlen=self.PERIOD); self._dm_plus_buf = deque(maxlen=self.PERIOD); self._dm_minus_buf = deque(maxlen=self.PERIOD)
        self._dx_buf = deque(maxlen=self.PERIOD); self._adx_history = deque(maxlen=6)
        self.adx = 0.0; self.di_plus = 0.0; self.di_minus = 0.0; self._n = 0

    def reset(self):
        self._highs.clear(); self._lows.clear(); self._closes.clear(); self._tr_buf.clear(); self._dm_plus_buf.clear(); self._dm_minus_buf.clear()
        self._dx_buf.clear(); self._adx_history.clear(); self.adx = self.di_plus = self.di_minus = 0.0; self._n = 0

    def on_candle(self, candle: Candle) -> SignalVote:
        self._n += 1; self._highs.append(candle.high); self._lows.append(candle.low); self._closes.append(candle.close)
        if len(self._highs) < 2: return SignalVote("ADX", "NEUTRAL", 0.0, "init")

        ph = self._highs[-2]; pl = self._lows[-2]; pc = self._closes[-2]
        tr = max(candle.high - candle.low, abs(candle.high - pc), abs(candle.low - pc))
        dm_plus  = max(candle.high - ph, 0) if (candle.high - ph) > (pl - candle.low) else 0
        dm_minus = max(pl - candle.low, 0) if (pl - candle.low) > (candle.high - ph) else 0

        self._tr_buf.append(tr); self._dm_plus_buf.append(dm_plus); self._dm_minus_buf.append(dm_minus)
        if self._n < self.PERIOD + 1: return SignalVote("ADX", "NEUTRAL", 0.0, "warming")

        atr14 = float(np.mean(list(self._tr_buf)))
        if atr14 <= 0: return SignalVote("ADX", "NEUTRAL", 0.15, "atr_zero")

        self.di_plus  = 100 * float(np.mean(list(self._dm_plus_buf)))  / atr14
        self.di_minus = 100 * float(np.mean(list(self._dm_minus_buf))) / atr14
        dx = 100 * abs(self.di_plus - self.di_minus) / (self.di_plus + self.di_minus) if (self.di_plus + self.di_minus) > 0 else 0
        self._dx_buf.append(dx); self.adx = float(np.mean(list(self._dx_buf))); self._adx_history.append(self.adx)

        if self.adx < 20: return SignalVote("ADX", "NEUTRAL", 0.05, f"ADX={self.adx:.0f}<20")
        base_score = min(0.50 + (self.adx - 25) / 100, 0.85) if self.adx >= 25 else 0.42

        if self.di_plus > self.di_minus: return SignalVote("ADX", "CE", min(base_score, 0.92), f"ADX={self.adx:.0f} DI+>DI-")
        elif self.di_minus > self.di_plus: return SignalVote("ADX", "PE", min(base_score, 0.92), f"ADX={self.adx:.0f} DI->DI+")
        return SignalVote("ADX", "NEUTRAL", 0.20, f"ADX={self.adx:.0f} DI_equal")

    def current_vote(self) -> SignalVote:
        if self.adx < 20: return SignalVote("ADX", "NEUTRAL", 0.05, f"ADX<20")
        if self.adx >= 25 and self.di_plus > self.di_minus: return SignalVote("ADX", "CE", min(0.50 + (self.adx-25)/100, 0.90), f"ADX")
        if self.adx >= 25 and self.di_minus > self.di_plus: return SignalVote("ADX", "PE", min(0.50 + (self.adx-25)/100, 0.90), f"ADX")
        return SignalVote("ADX", "NEUTRAL", 0.20, "ADX")

# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL 13: 15-MINUTE BREAKOUT
# ─────────────────────────────────────────────────────────────────────────────
class FifteenMinBreakout:
    CANDLES_PER_BAR = 15; MIN_BARS = 2
    def __init__(self):
        self._min_candles = []; self._completed_bars = deque(maxlen=10)
        self._current_high = float('-inf'); self._current_low  = float('inf'); self._current_open = float('nan')
        self._last_vote = SignalVote("BREAKOUT15", "NEUTRAL", 0.0, "cold")

    def reset(self):
        self._min_candles.clear(); self._completed_bars.clear()
        self._current_high = float('-inf'); self._current_low = float('inf'); self._current_open = float('nan')
        self._last_vote = SignalVote("BREAKOUT15", "NEUTRAL", 0.0, "cold")

    def on_1min_candle(self, candle: Candle) -> Optional[SignalVote]:
        self._min_candles.append(candle)
        if math.isnan(self._current_open): self._current_open = candle.open
        self._current_high = max(self._current_high, candle.high); self._current_low  = min(self._current_low,  candle.low)

        if len(self._min_candles) >= self.CANDLES_PER_BAR:
            bar = Candle(ts=self._min_candles[0].ts, open=self._min_candles[0].open, high=self._current_high, low=self._current_low, close=self._min_candles[-1].close)
            self._completed_bars.append(bar); self._min_candles.clear()
            self._current_high = float('-inf'); self._current_low = float('inf'); self._current_open = float('nan')
            self._last_vote = self._compute(bar.close)
            return self._last_vote
        return None

    def _compute(self, current_price: float) -> SignalVote:
        if len(self._completed_bars) < self.MIN_BARS: return SignalVote("BREAKOUT15", "NEUTRAL", 0.0, "warming")
        bars = list(self._completed_bars); prev = bars[-2]; current_bar = bars[-1]

        if current_bar.close > prev.high:
            pct = (current_bar.close - prev.high) / prev.high
            return SignalVote("BREAKOUT15", "CE", min(0.55 + pct * 1000, 0.93), f"Close>PrevHigh +{pct:.3%}")
        if current_bar.close < prev.low:
            pct = (prev.low - current_bar.close) / prev.low
            return SignalVote("BREAKOUT15", "PE", min(0.55 + pct * 1000, 0.93), f"Close<PrevLow -{pct:.3%}")
        return SignalVote("BREAKOUT15", "NEUTRAL", 0.3, "Inside")

    def current_vote(self) -> SignalVote:
        return self._last_vote

# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL 14: OPENING RANGE BREAKOUT
# ─────────────────────────────────────────────────────────────────────────────
class OpeningRangeBreakout:
    ORB_MINUTES = 15
    def __init__(self):
        self._orb_high = float('nan'); self._orb_low = float('nan'); self._orb_set = False; self._orb_candles_seen = 0
        self._last_vote = SignalVote("ORB", "NEUTRAL", 0.0, "forming")

    def reset(self):
        self._orb_high = float('nan'); self._orb_low = float('nan'); self._orb_set = False; self._orb_candles_seen = 0
        self._last_vote = SignalVote("ORB", "NEUTRAL", 0.0, "forming")

    def on_1min_candle(self, candle: Candle):
        if self._orb_set: return
        self._orb_candles_seen += 1
        if math.isnan(self._orb_high): self._orb_high = candle.high; self._orb_low = candle.low
        else: self._orb_high = max(self._orb_high, candle.high); self._orb_low  = min(self._orb_low, candle.low)
        if self._orb_candles_seen >= self.ORB_MINUTES: self._orb_set = True

    def update(self, price: float) -> SignalVote:
        if not self._orb_set or math.isnan(self._orb_high): return SignalVote("ORB", "NEUTRAL", 0.0, "forming")
        orb_range = max(self._orb_high - self._orb_low, 1.0)
        if price > self._orb_high:
            self._last_vote = SignalVote("ORB", "CE", min(0.58 + ((price - self._orb_high) / orb_range) * 0.7, 0.93), "Above_ORB")
        elif price < self._orb_low:
            self._last_vote = SignalVote("ORB", "PE", min(0.58 + ((self._orb_low - price) / orb_range) * 0.7, 0.93), "Below_ORB")
        else: self._last_vote = SignalVote("ORB", "NEUTRAL", 0.2, "Inside_ORB")
        return self._last_vote

    def current_vote(self) -> SignalVote:
        return self._last_vote

# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL 15: FUTURES OI BUILDUP
# ─────────────────────────────────────────────────────────────────────────────
class FuturesOIBuildup:
    SNAP_INTERVAL = 120; MIN_OI_CHANGE = 0.005
    def __init__(self):
        self._snapshots = deque(maxlen=6); self._last_ts = 0.0
        self._last_vote = SignalVote("MKT_OI", "NEUTRAL", 0.0, "cold")

    def reset(self):
        self._snapshots.clear(); self._last_ts = 0.0; self._last_vote = SignalVote("MKT_OI", "NEUTRAL", 0.0, "cold")

    def update(self, futures_price: float, futures_oi: float, ce_oi: float = 0.0, pe_oi: float = 0.0) -> SignalVote:
        now = time.monotonic(); total_oi = ce_oi + pe_oi
        if total_oi <= 0: return self._last_vote
        self._snapshots.append({'ts': now, 'price': futures_price, 'ce_oi': ce_oi, 'pe_oi': pe_oi, 'total': total_oi})
        if now - self._last_ts < self.SNAP_INTERVAL or len(self._snapshots) < 2: return self._last_vote
        self._last_ts = now
        snap_old = self._snapshots[0]; snap_new = self._snapshots[-1]
        price_delta = snap_new['price'] - snap_old['price']; total_old = max(snap_old['total'], 1)
        ce_delta_pct = (snap_new['ce_oi'] - snap_old['ce_oi']) / total_old; pe_delta_pct = (snap_new['pe_oi'] - snap_old['pe_oi']) / total_old
        net_oi = pe_delta_pct - ce_delta_pct; mag = min(abs(net_oi) * 20, 0.25)
        price_up = price_delta > 1.0; price_dn = price_delta < -1.0
        pe_dom = (snap_new['pe_oi'] - snap_old['pe_oi']) > (snap_new['ce_oi'] - snap_old['ce_oi']) and abs(net_oi) > self.MIN_OI_CHANGE
        ce_dom = (snap_new['ce_oi'] - snap_old['ce_oi']) > (snap_new['pe_oi'] - snap_old['pe_oi']) and abs(net_oi) > self.MIN_OI_CHANGE

        if price_up and ce_dom: self._last_vote = SignalVote("MKT_OI", "CE", min(0.62+mag, 0.90), "LongBuildup")
        elif price_dn and pe_dom: self._last_vote = SignalVote("MKT_OI", "PE", min(0.62+mag, 0.90), "ShortBuildup")
        elif price_up and pe_dom: self._last_vote = SignalVote("MKT_OI", "CE", min(0.52+mag, 0.75), "ShortCovering")
        elif price_dn and ce_dom: self._last_vote = SignalVote("MKT_OI", "PE", min(0.52+mag, 0.75), "LongUnwinding")
        else: self._last_vote = SignalVote("MKT_OI", "NEUTRAL", 0.2, "unclear")
        return self._last_vote

    def current_vote(self) -> SignalVote: return self._last_vote

# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL 16: COI PCR
# ─────────────────────────────────────────────────────────────────────────────
class COIPCRSignal:
    SNAP_INTERVAL = 120; STRONG_BULL = 0.30; STRONG_BEAR = -0.30
    def __init__(self):
        self._base_ce = 0.0; self._base_pe = 0.0; self._baseline_set = False; self._last_ts = 0.0
        self._last_vote = SignalVote("COI_PCR", "NEUTRAL", 0.0, "cold")

    def reset(self):
        self._base_ce = 0.0; self._base_pe = 0.0; self._baseline_set = False; self._last_ts = 0.0
        self._last_vote = SignalVote("COI_PCR", "NEUTRAL", 0.0, "cold")

    def update(self, total_ce_oi: float, total_pe_oi: float) -> SignalVote:
        now = time.monotonic()
        if total_ce_oi <= 0 or total_pe_oi <= 0: return self._last_vote
        if not self._baseline_set:
            self._base_ce = total_ce_oi; self._base_pe = total_pe_oi; self._baseline_set = True
            return SignalVote("COI_PCR", "NEUTRAL", 0.0, "baseline_set")
        if now - self._last_ts < self.SNAP_INTERVAL: return self._last_vote
        self._last_ts = now
        ce_coi = total_ce_oi - self._base_ce; pe_coi = total_pe_oi - self._base_pe
        denom  = abs(pe_coi) + abs(ce_coi)
        if denom < 1: return SignalVote("COI_PCR", "NEUTRAL", 0.2, "insufficient_coi")
        strength = (pe_coi - ce_coi) / denom
        if strength > self.STRONG_BULL: self._last_vote = SignalVote("COI_PCR", "PE", min(0.50 + strength * 0.6, 0.88), "PE_Buy")
        elif strength < self.STRONG_BEAR: self._last_vote = SignalVote("COI_PCR", "CE", min(0.50 + abs(strength) * 0.6, 0.88), "CE_Buy")
        else: self._last_vote = SignalVote("COI_PCR", "NEUTRAL", 0.2, "balanced")
        return self._last_vote

    def current_vote(self) -> SignalVote: return self._last_vote

# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL 17: PUT-CALL PARITY
# ─────────────────────────────────────────────────────────────────────────────
class PutCallParitySignal:
    NOISE_THRESHOLD = 8.0; SIGNAL_THRESHOLD = 15.0; STRONG_THRESHOLD = 25.0; MIN_TICKS = 3
    def __init__(self): self._drift_buf = deque(maxlen=10); self._n = 0
    def reset(self): self._drift_buf.clear(); self._n = 0

    def update(self, atm_strike: float, ce_ltp: float, pe_ltp: float, futures_price: float) -> SignalVote:
        self._n += 1
        if atm_strike <= 0 or ce_ltp <= 0 or pe_ltp <= 0 or futures_price <= 0: return SignalVote("PCP", "NEUTRAL", 0.0, "no_data")
        f_implied = atm_strike + ce_ltp - pe_ltp; drift = f_implied - futures_price
        self._drift_buf.append(drift)
        if len(self._drift_buf) < self.MIN_TICKS: return SignalVote("PCP", "NEUTRAL", 0.0, "warming")

        sorted_drifts = sorted(self._drift_buf)
        median_drift = sorted_drifts[len(sorted_drifts) // 2]; abs_drift = abs(median_drift)

        if abs_drift <= self.NOISE_THRESHOLD: return SignalVote("PCP", "NEUTRAL", 0.2, "noise")
        if abs_drift >= self.STRONG_THRESHOLD: score = min(0.75 + (abs_drift - self.STRONG_THRESHOLD) / 100, 0.92)
        elif abs_drift >= self.SIGNAL_THRESHOLD: score = 0.60 + (abs_drift - self.SIGNAL_THRESHOLD) / (self.STRONG_THRESHOLD - self.SIGNAL_THRESHOLD) * 0.15
        else: score = 0.50 + (abs_drift - self.NOISE_THRESHOLD) / (self.SIGNAL_THRESHOLD - self.NOISE_THRESHOLD) * 0.10

        if median_drift > 0: return SignalVote("PCP", "CE", round(score, 3), "PCP_CE")
        else: return SignalVote("PCP", "PE", round(score, 3), "PCP_PE")

# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL 18: ANCHORED VWAP
# ─────────────────────────────────────────────────────────────────────────────
class AnchoredVWAPSignal:
    PIVOT_LOOKBACK = 5; MAX_ANCHORS = 3; MIN_CANDLES = 10
    def __init__(self):
        self._candle_closes = deque(maxlen=200); self._candle_highs = deque(maxlen=200); self._candle_lows = deque(maxlen=200)
        self._n = 0; self._res_anchors = []; self._sup_anchors = []; self._prev_fut = float('nan')
        self._last_vote = SignalVote("AVWAP", "NEUTRAL", 0.0, "cold")

    def reset(self):
        self._candle_closes.clear(); self._candle_highs.clear(); self._candle_lows.clear()
        self._n = 0; self._res_anchors.clear(); self._sup_anchors.clear(); self._prev_fut = float('nan')
        self._last_vote = SignalVote("AVWAP", "NEUTRAL", 0.0, "cold")

    def _compute_avwap(self, anchor_idx: int) -> float:
        closes = list(self._candle_closes)
        if anchor_idx >= len(closes) or anchor_idx < 0: return float('nan')
        subset = closes[anchor_idx:]
        return float(np.mean(subset)) if subset else float('nan')

    def on_candle(self, candle: Candle):
        self._candle_closes.append(candle.close); self._candle_highs.append(candle.high); self._candle_lows.append(candle.low)
        self._n += 1
        pl = self.PIVOT_LOOKBACK
        if self._n < pl * 2 + 1: return

        highs = list(self._candle_highs); lows = list(self._candle_lows)
        pivot_idx = len(highs) - pl - 1
        if pivot_idx < pl: return
        pivot_high_val = highs[pivot_idx]; pivot_low_val = lows[pivot_idx]

        window_h = highs[pivot_idx - pl: pivot_idx + pl + 1]; window_l = lows[pivot_idx - pl: pivot_idx + pl + 1]
        if pivot_high_val == max(window_h):
            self._res_anchors.append((len(self._candle_closes) - pl - 1, pivot_high_val))
            if len(self._res_anchors) > self.MAX_ANCHORS: self._res_anchors.pop(0)
        if pivot_low_val == min(window_l):
            self._sup_anchors.append((len(self._candle_closes) - pl - 1, pivot_low_val))
            if len(self._sup_anchors) > self.MAX_ANCHORS: self._sup_anchors.pop(0)

    def update(self, futures_price: float) -> SignalVote:
        if self._n < self.MIN_CANDLES: return SignalVote("AVWAP", "NEUTRAL", 0.0, "warming")
        prev = self._prev_fut; curr = futures_price; self._prev_fut = curr
        if math.isnan(prev) or prev <= 0 or curr <= 0: return self._last_vote

        best_ce_score = 0.0; best_ce_reason = ""; best_pe_score = 0.0; best_pe_reason = ""
        for anchor_idx, anchor_price in self._res_anchors:
            avwap = self._compute_avwap(anchor_idx)
            if math.isnan(avwap) or avwap <= 0: continue
            if prev <= avwap < curr:
                score = min(0.62 + ((curr - avwap) / avwap) * 50, 0.88)
                if score > best_ce_score: best_ce_score = score; best_ce_reason = "AVWAP_break↑"
            elif curr > avwap and anchor_price > avwap:
                score = min(0.52 + ((curr - avwap) / avwap) * 30, 0.72)
                if score > best_ce_score: best_ce_score = score; best_ce_reason = "Above_res_AVWAP"

        for anchor_idx, anchor_price in self._sup_anchors:
            avwap = self._compute_avwap(anchor_idx)
            if math.isnan(avwap) or avwap <= 0: continue
            if prev >= avwap > curr:
                score = min(0.62 + ((avwap - curr) / avwap) * 50, 0.88)
                if score > best_pe_score: best_pe_score = score; best_pe_reason = "AVWAP_break↓"
            elif curr < avwap and anchor_price < avwap:
                score = min(0.52 + ((avwap - curr) / avwap) * 30, 0.72)
                if score > best_pe_score: best_pe_score = score; best_pe_reason = "Below_sup_AVWAP"

        if best_ce_score > 0.60 and best_ce_score >= best_pe_score: self._last_vote = SignalVote("AVWAP", "CE", best_ce_score, best_ce_reason)
        elif best_pe_score > 0.60: self._last_vote = SignalVote("AVWAP", "PE", best_pe_score, best_pe_reason)
        else: self._last_vote = SignalVote("AVWAP", "NEUTRAL", 0.20, "no_break")
        return self._last_vote

    def current_vote(self) -> SignalVote: return self._last_vote

# ─────────────────────────────────────────────────────────────────────────────
# DIVERGENCE DETECTOR (used by engine)
# ─────────────────────────────────────────────────────────────────────────────
class RSIDivergenceDetector:
    MIN_CANDLES = 5
    def __init__(self):
        self._price_highs: deque = deque(maxlen=10)
        self._price_lows: deque  = deque(maxlen=10)
        self._rsi_at_high: deque = deque(maxlen=10)
        self._rsi_at_low: deque  = deque(maxlen=10)
        self._candle_count = 0
        self._last_candle_high = 0.0
        self._last_candle_low  = float('inf')
        self.bearish_divergence = False
        self.bullish_divergence = False
        self._warning = ""

    def reset(self):
        self._price_highs.clear(); self._price_lows.clear()
        self._rsi_at_high.clear(); self._rsi_at_low.clear()
        self._candle_count = 0; self._last_candle_high = 0.0; self._last_candle_low = float('inf')
        self.bearish_divergence = False; self.bullish_divergence = False; self._warning = ""

    def on_candle(self, candle: Candle, rsi: float):
        self._candle_count += 1
        self.bearish_divergence = False; self.bullish_divergence = False; self._warning = ""

        if candle.high > self._last_candle_high:
            self._price_highs.append(candle.high)
            self._rsi_at_high.append(rsi)
        if candle.low < self._last_candle_low:
            self._price_lows.append(candle.low)
            self._rsi_at_low.append(rsi)

        self._last_candle_high = candle.high
        self._last_candle_low  = candle.low

        if self._candle_count < self.MIN_CANDLES:
            return

        if len(self._price_highs) >= 2 and len(self._rsi_at_high) >= 2:
            ph = list(self._price_highs); rh = list(self._rsi_at_high)
            if ph[-1] > ph[-2] and rh[-1] < rh[-2] - 2.0:
                self.bearish_divergence = True
                self._warning = f"BEARISH_DIV: price HH {ph[-1]:.0f}>{ph[-2]:.0f} but RSI LH {rh[-1]:.0f}<{rh[-2]:.0f}"

        if len(self._price_lows) >= 2 and len(self._rsi_at_low) >= 2:
            pl = list(self._price_lows); rl = list(self._rsi_at_low)
            if pl[-1] < pl[-2] and rl[-1] > rl[-2] + 2.0:
                self.bullish_divergence = True
                self._warning = f"BULLISH_DIV: price LL {pl[-1]:.0f}<{pl[-2]:.0f} but RSI HL {rl[-1]:.0f}>{rl[-2]:.0f}"

    @property
    def warning(self) -> str:
        return self._warning

# ─────────────────────────────────────────────────────────────────────────────
# MAIN ENGINE
# ─────────────────────────────────────────────────────────────────────────────
class NiftyEngine:
    def __init__(self):
        self.candles        = CandleAggregator()
        self.candles_5m     = FiveMinCandleAggregator()
        self.vwap_signal    = FuturesVWAPSignal()
        self.rsi_signal     = FuturesRSISignal()
        self.momentum       = FuturesMomentumSignal()
        self.opt_oi         = OptionsOIStructure()
        self.prem_vel       = PremiumVsForwardSignal()
        self.vwap_retest    = VWAPRetestSignal()
        self.max_pain       = MaxPainOIWall()
        self.structure      = FuturesPriceStructure()
        self.atr_calc       = ATRCalculator()
        self.transition     = ConvictionTransitionDetector()
        self.rsi_divergence = RSIDivergenceDetector()
        self.macd_hist      = MACDHistogramSignal()
        self.supertrend     = SupertrendSignal()
        self.bb_squeeze     = BollingerSqueezeSignal()
        self.adx_filter     = ADXTrendFilter()
        self.breakout15     = FifteenMinBreakout()
        self.orb            = OpeningRangeBreakout()
        self.fut_oi_buildup = FuturesOIBuildup()
        self.coi_pcr        = COIPCRSignal()
        self.pcp            = PutCallParitySignal()
        self.avwap          = AnchoredVWAPSignal()
        self.vix_tracker    = VIXTracker()
        self.thesis_tracker = ThesisTracker()
        self.price_velocity = PriceVelocityFilter()
        self.vwap_retest.set_vwap_ref(self.vwap_signal)

        self._tick_count    = 0
        self._oi_snaps_taken = 0
        self._last_result: Optional[EngineResult] = None
        self._session_start = time.monotonic()

        self._last_rsi_vote        = SignalVote("RSI",        "NEUTRAL", 0.0, "cold")
        self._last_macd_vote       = SignalVote("MACD_HIST",  "NEUTRAL", 0.0, "cold")
        self._last_supertrend_vote = SignalVote("SUPERTREND", "NEUTRAL", 0.0, "cold")
        self._last_bb_squeeze_vote = SignalVote("BB_SQUEEZE", "NEUTRAL", 0.0, "cold")
        self._last_adx_vote        = SignalVote("ADX",        "NEUTRAL", 0.0, "cold")
        self._last_breakout15_vote = SignalVote("BREAKOUT15", "NEUTRAL", 0.0, "cold")
        self._last_prem_vel_reason = ""

    def reset_session(self):
        self.candles.reset(); self.candles_5m.reset()
        self.vwap_signal.reset(); self.rsi_signal.reset()
        self.momentum.reset(); self.opt_oi.reset(); self.prem_vel.reset()
        self.vwap_retest.reset(); self.max_pain.reset(); self.structure.reset()
        self.atr_calc.reset(); self.transition.reset(); self.rsi_divergence.reset()
        self.macd_hist.reset(); self.supertrend.reset()
        self.bb_squeeze.reset(); self.adx_filter.reset(); self.breakout15.reset()
        self.orb.reset(); self.fut_oi_buildup.reset(); self.coi_pcr.reset()
        self.pcp.reset(); self.avwap.reset()
        self.vix_tracker.reset(); self.thesis_tracker.reset(); self.price_velocity.reset()
        self._tick_count = 0; self._oi_snaps_taken = 0
        self._last_result = None; self._session_start = time.monotonic()
        self._last_rsi_vote        = SignalVote("RSI",        "NEUTRAL", 0.0, "cold")
        self._last_macd_vote       = SignalVote("MACD_HIST",  "NEUTRAL", 0.0, "cold")
        self._last_supertrend_vote = SignalVote("SUPERTREND", "NEUTRAL", 0.0, "cold")
        self._last_bb_squeeze_vote = SignalVote("BB_SQUEEZE", "NEUTRAL", 0.0, "cold")
        self._last_adx_vote        = SignalVote("ADX",        "NEUTRAL", 0.0, "cold")
        self._last_breakout15_vote = SignalVote("BREAKOUT15", "NEUTRAL", 0.0, "cold")
        self._last_prem_vel_reason = ""

    def update(self, snap, futures_price: float, futures_oi: float = 0.0,
               signal_weights: dict = None, vix_value: float = 0.0) -> EngineResult:
        self._tick_count += 1

        fut = futures_price if futures_price > 0 else snap.spot
        ce_ltp = snap.atm_ce_ltp if not math.isnan(snap.atm_ce_ltp) else 0.0
        pe_ltp = snap.atm_pe_ltp if not math.isnan(snap.atm_pe_ltp) else 0.0

        self.vix_tracker.update(vix_value=vix_value, spot=snap.spot,
                                 ce_ltp=ce_ltp, pe_ltp=pe_ltp)

        self.price_velocity.update(fut)

        completed_candle = self.candles.update(fut)
        if completed_candle:
            self.atr_calc.on_candle(completed_candle)
            self._last_rsi_vote        = self.rsi_signal.on_candle(completed_candle)
            self._last_macd_vote       = self.macd_hist.on_candle(completed_candle)
            self._last_supertrend_vote = self.supertrend.on_candle(completed_candle)
            self._last_bb_squeeze_vote = self.bb_squeeze.on_candle(completed_candle)
            self._last_adx_vote        = self.adx_filter.on_candle(completed_candle)
            self.rsi_divergence.on_candle(completed_candle, self.rsi_signal.rsi)
            b15_vote = self.breakout15.on_1min_candle(completed_candle)
            if b15_vote is not None: self._last_breakout15_vote = b15_vote
            self.orb.on_1min_candle(completed_candle)
            self.avwap.on_candle(completed_candle)
            self.candles_5m.on_1min_candle(completed_candle)

        s1  = self.vwap_signal.update(fut)
        s2  = self._last_rsi_vote        or self.rsi_signal.current_vote()
        s3  = self.momentum.update(fut)
        s4, smart_money = self.opt_oi.update(snap)
        s5  = self.prem_vel.update(fut, ce_ltp, pe_ltp)
        s6  = self.vwap_retest.update(fut)
        s7  = self.max_pain.update(snap)
        s8  = self.structure.update(fut)
        s9  = self._last_macd_vote       or self.macd_hist.current_vote()
        s10 = self._last_supertrend_vote or self.supertrend.current_vote()
        s11 = self._last_bb_squeeze_vote or self.bb_squeeze.current_vote()
        s12 = self._last_adx_vote        or self.adx_filter.current_vote()
        s13 = self._last_breakout15_vote
        s14 = self.orb.update(fut)
        s15 = self.fut_oi_buildup.update(fut, futures_oi, ce_oi=snap.total_call_oi, pe_oi=snap.total_put_oi)
        s16 = self.coi_pcr.update(snap.total_call_oi, snap.total_put_oi)
        s17 = self.pcp.update(snap.atm_strike, ce_ltp, pe_ltp, fut)
        s18 = self.avwap.update(fut)

        self._last_prem_vel_reason = s5.reason
        signals = [s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15, s16, s17, s18]

        reversal_warnings = []
        if self.rsi_divergence.bearish_divergence: reversal_warnings.append(f"RSI_BEAR_DIV:{self.rsi_divergence.warning}")
        if self.rsi_divergence.bullish_divergence: reversal_warnings.append(f"RSI_BULL_DIV:{self.rsi_divergence.warning}")
        if "FutUp_CE_lag" in self._last_prem_vel_reason: reversal_warnings.append(f"PREM_BEAR_DIV")
        if "FutDn_PE_lag" in self._last_prem_vel_reason: reversal_warnings.append(f"PREM_BULL_DIV")
        if "LH_only" in s8.reason: reversal_warnings.append(f"STRUCT_LH_WARN")
        if "HL_only" in s8.reason: reversal_warnings.append(f"STRUCT_HL_WARN")
        if self.vix_tracker.is_vix_spike():
            reversal_warnings.append(f"VIX_SPIKE:{self.vix_tracker.vix:.1f}")

        signals = apply_freshness_decay(signals)
        vote_detail = [f"{s.name}:{s.direction}({s.score:.0%})[{s.reason}]" for s in signals]

        vix_sl_mult = self.vix_tracker.sl_multiplier()
        sl_pts  = self.atr_calc.sl_points(vix_mult=vix_sl_mult)
        sl_pct  = self.atr_calc.sl_pct_of_premium(vix_mult=vix_sl_mult)
        tgt_pts = sl_pts * 3.0

        if smart_money in ("CONDOR", "STRADDLE"):
            result = EngineResult(direction="NEUTRAL", score=0.0, votes_for=0, vote_detail=vote_detail, entry_allowed=False, blocked_reason=f"SmartMoney:{smart_money}", suggested_sl_pts=sl_pts, suggested_sl_pct=sl_pct, suggested_tgt_pts=tgt_pts, smart_money_bias=smart_money, reversal_warnings=reversal_warnings, vix_regime=self.vix_tracker.regime)
            self._last_result = result; return result

        if self._tick_count < 30:
            result = EngineResult(direction="NEUTRAL", score=0.0, votes_for=0, vote_detail=vote_detail, entry_allowed=False, blocked_reason=f"Warming up ({self._tick_count}/30)", suggested_sl_pts=sl_pts, suggested_sl_pct=sl_pct, suggested_tgt_pts=tgt_pts, smart_money_bias=smart_money, reversal_warnings=reversal_warnings, vix_regime=self.vix_tracker.regime)
            self._last_result = result; return result

        if self.candles.n_candles < MIN_CANDLES_BEFORE_ENTRY:
            result = EngineResult(direction="NEUTRAL", score=0.0, votes_for=0, vote_detail=vote_detail, entry_allowed=False, blocked_reason=f"Candle warmup", suggested_sl_pts=sl_pts, suggested_sl_pct=sl_pct, suggested_tgt_pts=tgt_pts, smart_money_bias=smart_money, reversal_warnings=reversal_warnings, vix_regime=self.vix_tracker.regime)
            self._last_result = result; return result

        if not snap.is_clean:
            result = EngineResult(direction="NEUTRAL", score=0.0, votes_for=0, vote_detail=vote_detail, entry_allowed=False, blocked_reason="dirty_data", suggested_sl_pts=sl_pts, suggested_sl_pct=sl_pct, suggested_tgt_pts=tgt_pts, smart_money_bias=smart_money, reversal_warnings=reversal_warnings, vix_regime=self.vix_tracker.regime)
            self._last_result = result; return result

        if self.atr_calc.is_low_volatility():
            result = EngineResult(direction="NEUTRAL", score=0.0, votes_for=0, vote_detail=vote_detail, entry_allowed=False, blocked_reason="Low-Vol Regime: ATR below 60% of session median", suggested_sl_pts=sl_pts, suggested_sl_pct=sl_pct, suggested_tgt_pts=tgt_pts, smart_money_bias=smart_money, reversal_warnings=reversal_warnings, vix_regime=self.vix_tracker.regime)
            self._last_result = result; return result

        if ce_ltp > 0 and pe_ltp > 0 and snap.spot > 0:
            straddle_ratio = (ce_ltp + pe_ltp) / snap.spot
            if straddle_ratio < 0.006:
                result = EngineResult(direction="NEUTRAL", score=0.0, votes_for=0, vote_detail=vote_detail, entry_allowed=False, blocked_reason=f"Low-IV Regime: straddle/spot={straddle_ratio:.4f} < 0.006", suggested_sl_pts=sl_pts, suggested_sl_pct=sl_pct, suggested_tgt_pts=tgt_pts, smart_money_bias=smart_money, reversal_warnings=reversal_warnings, vix_regime=self.vix_tracker.regime)
                self._last_result = result; return result

        if self.vix_tracker.regime == VIXRegime.EXTREME and self.vix_tracker.is_vix_spike():
            result = EngineResult(direction="NEUTRAL", score=0.0, votes_for=0, vote_detail=vote_detail, entry_allowed=False, blocked_reason=f"VIX_EXTREME+SPIKE: VIX={self.vix_tracker.vix:.1f}", suggested_sl_pts=sl_pts, suggested_sl_pct=sl_pct, suggested_tgt_pts=tgt_pts, smart_money_bias=smart_money, reversal_warnings=reversal_warnings, vix_regime=self.vix_tracker.regime)
            self._last_result = result; return result

        SIGNAL_CATEGORIES = {
            "VWAP": "TREND", "VWAP_RETEST": "TREND", "STRUCTURE": "TREND",
            "AVWAP": "TREND", "SUPERTREND": "TREND", "BREAKOUT15": "TREND", "ORB": "TREND",
            "RSI": "MOMENTUM", "MOMENTUM": "MOMENTUM", "MACD_HIST": "MOMENTUM",
            "BB_SQUEEZE": "MOMENTUM", "ADX": "MOMENTUM",
            "OPT_OI": "OPTIONS", "PREM_VEL": "OPTIONS", "MAX_PAIN": "OPTIONS",
            "MKT_OI": "OPTIONS", "COI_PCR": "OPTIONS", "PCP": "OPTIONS",
        }

        CATEGORY_CAPS = {
            "MOMENTUM": 2.0,
            "TREND":    3.0,
            "OPTIONS":  3.5,
        }

        ce_votes = [(s.name, s.score) for s in signals if s.direction == "CE"]
        pe_votes = [(s.name, s.score) for s in signals if s.direction == "PE"]
        n_ce = len(ce_votes)
        n_pe = len(pe_votes)

        def calculate_capped_weight(votes, weights_dict):
            raw_cats = {"MOMENTUM": 0.0, "TREND": 0.0, "OPTIONS": 0.0}
            for name, _ in votes:
                cat = SIGNAL_CATEGORIES.get(name)
                if cat: raw_cats[cat] += weights_dict.get(name, 1.0)

            capped_weight = 0.0; active_cats = set()
            for cat, raw_val in raw_cats.items():
                if raw_val > 0:
                    capped_weight += min(raw_val, CATEGORY_CAPS[cat])
                    active_cats.add(cat)
            return capped_weight, active_cats

        effective_weights = dict(SIGNAL_WEIGHTS)
        if signal_weights: effective_weights.update(signal_weights)

        ce_weight, ce_categories = calculate_capped_weight(ce_votes, effective_weights)
        pe_weight, pe_categories = calculate_capped_weight(pe_votes, effective_weights)

        wt = self.vix_tracker.weight_threshold()
        if self.atr_calc.is_high_volatility(): wt *= 1.15

        dominant_dir = "NEUTRAL"; dominant_votes = 0; dominant_score = 0.0
        dominant_weight = 0.0; dominant_cats = set()

        if ce_weight >= wt and ce_weight > pe_weight:
            dominant_dir = "CE"; dominant_votes = n_ce; dominant_weight = ce_weight; dominant_cats = ce_categories
        elif pe_weight >= wt and pe_weight > ce_weight:
            dominant_dir = "PE"; dominant_votes = n_pe; dominant_weight = pe_weight; dominant_cats = pe_categories

        if dominant_dir != "NEUTRAL" and len(dominant_cats) < 3:
            result = EngineResult(direction="NEUTRAL", score=0.0, votes_for=dominant_votes, vote_detail=vote_detail, entry_allowed=False, blocked_reason=f"Need 3 categories: {dominant_dir} has {dominant_weight:.1f}w from {list(dominant_cats)}.", suggested_sl_pts=sl_pts, suggested_sl_pct=sl_pct, suggested_tgt_pts=tgt_pts, smart_money_bias=smart_money, reversal_warnings=reversal_warnings, vix_regime=self.vix_tracker.regime)
            self._last_result = result; return result

        if dominant_dir == "NEUTRAL":
            dominant = "CE" if ce_weight >= pe_weight else "PE"
            result = EngineResult(direction="NEUTRAL", score=0.0, votes_for=max(n_ce, n_pe), vote_detail=vote_detail, entry_allowed=False, blocked_reason=(f"Insufficient votes: CE={n_ce}({ce_weight:.1f}w) PE={n_pe}({pe_weight:.1f}w) (need {wt:.1f}w). Leading: {dominant}."), suggested_sl_pts=sl_pts, suggested_sl_pct=sl_pct, suggested_tgt_pts=tgt_pts, smart_money_bias=smart_money, reversal_warnings=reversal_warnings, vix_regime=self.vix_tracker.regime)
            self._last_result = result; return result

        dom_votes_list = ce_votes if dominant_dir == "CE" else pe_votes
        weighted_score_sum = sum(effective_weights.get(name, 1.0) * score for name, score in dom_votes_list)
        raw_dom_weight = sum(effective_weights.get(name, 1.0) for name, _ in dom_votes_list)
        weighted_conviction = round(weighted_score_sum / raw_dom_weight, 3) if raw_dom_weight > 0 else 0.0

        conv_min = self.vix_tracker.conviction_floor()
        if weighted_conviction < conv_min:
            result = EngineResult(direction=dominant_dir, score=weighted_conviction, votes_for=dominant_votes, vote_detail=vote_detail, entry_allowed=False, blocked_reason=(f"Weak conviction: w_score={weighted_conviction:.2f} < {conv_min:.2f} (VIX:{self.vix_tracker.regime})"), suggested_sl_pts=sl_pts, suggested_sl_pct=sl_pct, suggested_tgt_pts=tgt_pts, smart_money_bias=smart_money, reversal_warnings=reversal_warnings, vix_regime=self.vix_tracker.regime)
            self._last_result = result; return result

        dominant_score = weighted_conviction

        vwap_dir = s1.direction; struct_dir = s8.direction
        if (vwap_dir != "NEUTRAL" and struct_dir != "NEUTRAL" and vwap_dir != struct_dir):
            dominant_score = max(0.0, dominant_score - 0.05)

        b15_dir = s13.direction
        if b15_dir != "NEUTRAL" and b15_dir != dominant_dir:
            result = EngineResult(direction="NEUTRAL", score=0.0, votes_for=dominant_votes, vote_detail=vote_detail, entry_allowed=False, blocked_reason=(f"15-min breakout opposes dominant"), suggested_sl_pts=sl_pts, suggested_sl_pct=sl_pct, suggested_tgt_pts=tgt_pts, smart_money_bias=smart_money, reversal_warnings=reversal_warnings, vix_regime=self.vix_tracker.regime)
            self._last_result = result; return result

        htf_trend = self.candles_5m.trend
        if htf_trend != "NEUTRAL" and htf_trend != dominant_dir:
            dominant_score = max(0.0, dominant_score - 0.04)

        is_fresh, transition_reason = self.transition.check(dominant_dir, dominant_score)
        if not is_fresh:
            result = EngineResult(direction=dominant_dir, score=dominant_score * 0.5, votes_for=dominant_votes, vote_detail=vote_detail, entry_allowed=False, blocked_reason=f"Stale conviction: {transition_reason}", suggested_sl_pts=sl_pts, suggested_sl_pct=sl_pct, suggested_tgt_pts=tgt_pts, smart_money_bias=smart_money, reversal_warnings=reversal_warnings, vix_regime=self.vix_tracker.regime)
            self._last_result = result; return result

        b15_tgt_mult = 3.5 if b15_dir == dominant_dir else 3.0
        final_score = min(dominant_score + (0.04 if b15_dir == dominant_dir else 0.0), 0.99)
        if htf_trend == dominant_dir:
            final_score = min(final_score + 0.03, 0.99)
        final_tgt   = sl_pts * b15_tgt_mult

        vel_ok, vel_value = self.price_velocity.velocity_confirms(dominant_dir)
        if not vel_ok:
            result = EngineResult(direction=dominant_dir, score=final_score, votes_for=dominant_votes, vote_detail=vote_detail, entry_allowed=False, blocked_reason=f"Price velocity opposes: vel={vel_value:+.2f}pts/s vs {dominant_dir}", suggested_sl_pts=sl_pts, suggested_sl_pct=sl_pct, suggested_tgt_pts=final_tgt, smart_money_bias=smart_money, reversal_warnings=reversal_warnings, vix_regime=self.vix_tracker.regime)
            self._last_result = result; return result

        candles = self.candles.closed_candles
        if len(candles) >= 5:
            recent_5 = candles[-5:]
            recent_high = max(c.high for c in recent_5)
            recent_low  = min(c.low  for c in recent_5)
            recent_range = recent_high - recent_low
            current_price = fut

            if recent_range > 0:
                position = (current_price - recent_low) / recent_range
                is_hv = self.atr_calc.is_high_volatility()
                max_ce_pos = 0.55 if is_hv else 0.80
                min_pe_pos = 0.45 if is_hv else 0.20

                if dominant_dir == "CE" and position > max_ce_pos:
                    result = EngineResult(direction=dominant_dir, score=final_score, votes_for=dominant_votes, vote_detail=vote_detail, entry_allowed=False, blocked_reason=f"Chasing Price: At {position:.0%} of range. Waiting for cheaper CE entry.", suggested_sl_pts=sl_pts, suggested_sl_pct=sl_pct, suggested_tgt_pts=final_tgt, smart_money_bias=smart_money, reversal_warnings=reversal_warnings, vix_regime=self.vix_tracker.regime)
                    self._last_result = result; return result

                elif dominant_dir == "PE" and position < min_pe_pos:
                    result = EngineResult(direction=dominant_dir, score=final_score, votes_for=dominant_votes, vote_detail=vote_detail, entry_allowed=False, blocked_reason=f"Chasing Price: At {position:.0%} of range. Waiting for cheaper PE entry.", suggested_sl_pts=sl_pts, suggested_sl_pct=sl_pct, suggested_tgt_pts=final_tgt, smart_money_bias=smart_money, reversal_warnings=reversal_warnings, vix_regime=self.vix_tracker.regime)
                    self._last_result = result; return result

        cat_count = len(dominant_cats)
        sig_count = dominant_votes
        avg_conf = final_score

        base_prob = 0.35 + (cat_count / 3) * 0.15 + min(sig_count / 18, 1.0) * 0.15 + avg_conf * 0.20
        if htf_trend == dominant_dir: base_prob += 0.05
        if self.vix_tracker.regime == VIXRegime.HIGH: base_prob -= 0.05
        if self.vix_tracker.regime == VIXRegime.EXTREME: base_prob -= 0.10
        prob = max(0.20, min(0.85, base_prob))

        entry_thesis = {
            "direction": dominant_dir,
            "vwap": self.vwap_signal.vwap if not math.isnan(self.vwap_signal.vwap) else 0.0,
            "supertrend": self.supertrend.direction,
            "structure": s8.direction,
            "htf_trend": htf_trend,
            "probability": prob,
            "vix_regime": self.vix_tracker.regime,
        }

        result = EngineResult(
            direction=dominant_dir, score=final_score, votes_for=dominant_votes,
            vote_detail=vote_detail, entry_allowed=True, blocked_reason="",
            suggested_sl_pts=sl_pts, suggested_sl_pct=sl_pct, suggested_tgt_pts=final_tgt,
            smart_money_bias=smart_money, reversal_warnings=reversal_warnings,
            vix_regime=self.vix_tracker.regime, entry_thesis=entry_thesis,
            probability=prob,
        )
        self._last_result = result
        return result

    @property
    def last_result(self) -> Optional[EngineResult]: return self._last_result

    def reset_after_exit(self, exit_reason: str = "SL HIT"):
        if exit_reason == "TRAIL SL": self.transition.soft_reset()
        else: self.transition.reset()
        self.thesis_tracker.reset()

    def soft_reset_after_trail(self): self.transition.soft_reset()

    def summary(self) -> str:
        r = self._last_result
        if r is None: return "NiftyEngine: no data"
        hv  = " HV!" if self.atr_calc.is_high_volatility() else ""
        vix = f" VIX:{self.vix_tracker.regime}" if self.vix_tracker.regime != "MID" else ""
        if r.entry_allowed: return (f"Engine:{r.direction} {r.score:.0%} ({r.votes_for}/18) SM:{r.smart_money_bias} P:{r.probability:.0%}{hv}{vix}")
        return (f"Engine:BLOCK {r.votes_for}/18 SM:{r.smart_money_bias} [{r.blocked_reason}]{hv}{vix}")

if __name__ == "__main__":
    print("hawk_engine.py v16.1 — unchanged from v16")