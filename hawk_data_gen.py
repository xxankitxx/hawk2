#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  HAWK DATA GEN v3 — Ultra-Realistic NIFTY HF Simulator                    ║
║                                                                              ║
║  March 2026 Market Context (sourced from live data):                       ║
║    • NIFTY Spot: ~22,500 – 23,200 (corrected ~15% from ATH 26,373)       ║
║    • India VIX: 17 – 27 (elevated due to US-Iran geopolitical tension)    ║
║    • Weekly expiry: Tuesday                                                ║
║    • Daily range: 150-300pt normal, 400-600pt on geo-tension days          ║
║    • Bearish bias with sharp relief rallies                                ║
║                                                                              ║
║  IMPROVEMENTS OVER v2:                                                      ║
║    1. Writes streaming JSON (one snapshot per line) — no full-load needed  ║
║    2. VIX field in every snapshot for engine v6 integration                ║
║    3. Micro-regime transitions with realistic autocorrelation              ║
║    4. Proper option chain with Black-Scholes + IV skew + smile            ║
║    5. Tick-level bid-ask bounce for realistic premium behavior             ║
║    6. Correlates VIX spikes with spot drops (fear=VIX up, spot down)      ║
║    7. OI dynamics: OI builds at round strikes, shifts intraday            ║
║    8. 3-4 ticks per second matching live Breeze feed                      ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import json
import random
import math
from datetime import datetime, timedelta
from typing import List, Tuple, Dict

# ─────────────────────────────────────────────────────────────────────────────
# REALISTIC NIFTY PARAMETERS (March 2026)
# ─────────────────────────────────────────────────────────────────────────────

NIFTY_BASE    = 22_800.0
STRIKE_STEP   = 50
LOT_SIZE      = 75

# India VIX (elevated March 2026: US-Iran tensions)
BASE_VIX      = 20.0
VIX_INTRADAY_RANGE = (14.0, 30.0)

# Day types with realistic probabilities for current bearish market
DAY_TYPES = {
    "TREND_UP":        0.15,
    "TREND_DOWN":      0.22,
    "RANGE_CHOPPY":    0.25,
    "GAP_TREND":       0.12,
    "GAP_FILL":        0.10,
    "BREAKOUT_FADE":   0.09,
    "V_REVERSAL":      0.07,
}


def norm(mu: float = 0.0, sigma: float = 1.0) -> float:
    return random.gauss(mu, sigma)


def generate_trading_days(start_date: datetime, num_days: int) -> List[datetime]:
    days = []
    current = start_date
    while len(days) < num_days:
        if current.weekday() < 5:
            days.append(current)
        current += timedelta(days=1)
    return days


def pick_day_type() -> str:
    r = random.random()
    cumulative = 0.0
    for dtype, prob in DAY_TYPES.items():
        cumulative += prob
        if r < cumulative:
            return dtype
    return "RANGE_CHOPPY"


def bs_option_price(S: float, K: float, T: float, r: float, sigma: float, option_type: str) -> float:
    if T <= 0 or sigma <= 0:
        intrinsic = max(S - K, 0) if option_type == 'call' else max(K - S, 0)
        return max(intrinsic, 0.05)

    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)

    def N(x):
        return 0.5 * (1 + math.erf(x / math.sqrt(2)))

    if option_type == 'call':
        price = S * N(d1) - K * math.exp(-r * T) * N(d2)
    else:
        price = K * math.exp(-r * T) * N(-d2) - S * N(-d1)

    return max(price, 0.05)


def get_iv_for_strike(atm_iv: float, spot: float, strike: float, is_put: bool) -> float:
    moneyness = (strike - spot) / spot
    put_premium = 0.015 if is_put else 0.0
    smile = 0.4 * (moneyness ** 2) * 100
    if is_put:
        skew = max(0, -moneyness) * 0.08 * 100
    else:
        skew = max(0, moneyness) * 0.03 * 100
    iv = atm_iv + put_premium + smile * 0.01 + skew * 0.01
    return max(0.08, min(0.80, iv))


def lunch_vol_factor(hour: int, minute: int) -> float:
    if 12 <= hour < 13:
        return 0.35 + 0.30 * abs(30 - minute) / 30
    elif hour == 11 and minute >= 45:
        return 0.70
    elif hour == 13 and minute < 15:
        return 0.70
    return 1.0


def _build_regime_schedule(day_type: str, daily_target: float, early_reversal: bool):
    regimes = []

    if day_type in ("TREND_UP", "TREND_DOWN"):
        sign = 1 if daily_target > 0 else -1
        abs_target = abs(daily_target)

        if early_reversal:
            fake_size = abs_target * random.uniform(0.15, 0.25)
            regimes = [
                (0,   25,  -sign * fake_size / 25,  1.4),
                (25,  60,   sign * abs_target * 0.006, 1.2),
                (60,  200,  sign * abs_target * 0.005, 1.0),
                (200, 280,  sign * abs_target * 0.001, 0.6),
                (280, 375,  sign * abs_target * 0.003, 1.2),
            ]
        else:
            regimes = [
                (0,   30,  sign * abs_target * 0.008, 1.5),
                (30,  120,  sign * abs_target * 0.005, 1.0),
                (120, 200,  sign * abs_target * 0.001, 0.5),
                (200, 300,  sign * abs_target * 0.004, 1.1),
                (300, 375,  sign * abs_target * 0.002, 0.9),
            ]

    elif day_type == "GAP_TREND":
        sign = 1 if daily_target > 0 else -1
        abs_t = abs(daily_target)
        regimes = [
            (0,   20,  sign * abs_t * 0.003, 1.3),
            (20,  150,  sign * abs_t * 0.006, 1.0),
            (150, 230,  0.0, 0.5),
            (230, 340,  sign * abs_t * 0.003, 1.0),
            (340, 375,  sign * abs_t * 0.001, 0.9),
        ]

    elif day_type == "GAP_FILL":
        sign = 1 if daily_target > 0 else -1
        abs_t = abs(daily_target)
        regimes = [
            (0,   15,  0.0, 1.8),
            (15,  120,  sign * abs_t * 0.007, 1.2),
            (120, 200,  0.0, 0.5),
            (200, 280,  sign * abs_t * 0.001, 0.6),
            (280, 375,  sign * abs_t * 0.002, 1.0),
        ]

    elif day_type == "BREAKOUT_FADE":
        sign = 1 if random.random() > 0.5 else -1
        spike_size = random.uniform(180, 320)
        fade_size  = spike_size * random.uniform(0.5, 0.7)
        regimes = [
            (0,   35,  sign * spike_size / 35, 1.8),
            (35,  90,  -sign * fade_size / 55, 1.4),
            (90,  200,  0.0, 0.6),
            (200, 280,  sign * spike_size * 0.001, 0.7),
            (280, 375, -sign * spike_size * 0.001, 0.9),
        ]

    elif day_type == "V_REVERSAL":
        sign = 1 if random.random() > 0.5 else -1
        first_leg = random.uniform(200, 350)
        second_leg = first_leg * random.uniform(0.85, 1.15)
        regimes = [
            (0,   20,  sign * first_leg * 0.005, 1.6),
            (20,  100, -sign * second_leg * 0.008, 1.5),
            (100, 180, -sign * second_leg * 0.005, 1.2),
            (180, 260,  0.0, 0.6),
            (260, 375, -sign * first_leg * 0.001, 1.0),
        ]

    else:  # RANGE_CHOPPY
        regimes = [
            (0,   45,  norm(0, 1.5),  1.3),
            (45,  100, norm(0, 1.0),  0.8),
            (100, 160, norm(0, 0.5),  0.6),
            (160, 230, norm(0, 1.5),  1.0),
            (230, 290, norm(0, 1.0),  0.8),
            (290, 375, norm(0, 1.5),  1.2),
        ]

    return regimes


def generate_intraday_spot_path(
    start_spot: float,
    day_type: str,
    prev_close: float
) -> List[Tuple[float, float, float]]:
    """Generate intraday ticks: (seconds_from_open, spot, vix)"""

    if day_type == "TREND_UP":
        daily_target   = random.uniform(250, 450)
        daily_noise    = random.uniform(0.008, 0.014)
        regime_bias    = random.uniform(0.03, 0.07)
        early_reversal = random.random() < 0.3
    elif day_type == "TREND_DOWN":
        daily_target   = -random.uniform(280, 500)
        daily_noise    = random.uniform(0.008, 0.015)
        regime_bias    = -random.uniform(0.03, 0.08)
        early_reversal = random.random() < 0.25
    elif day_type == "GAP_TREND":
        daily_target   = random.uniform(150, 300) * (1 if start_spot > prev_close else -1)
        daily_noise    = random.uniform(0.007, 0.012)
        regime_bias    = 0.02 * (1 if start_spot > prev_close else -1)
        early_reversal = False
    elif day_type == "GAP_FILL":
        gap = start_spot - prev_close
        daily_target   = -gap * random.uniform(0.7, 1.1)
        daily_noise    = random.uniform(0.008, 0.014)
        regime_bias    = -0.02 * (1 if gap > 0 else -1)
        early_reversal = False
    elif day_type == "BREAKOUT_FADE":
        spike = random.uniform(180, 320) * random.choice([1, -1])
        daily_target   = spike * random.uniform(-0.4, -0.6)
        daily_noise    = random.uniform(0.009, 0.015)
        regime_bias    = 0.0
        early_reversal = True
    elif day_type == "V_REVERSAL":
        daily_target   = random.uniform(200, 380) * random.choice([1, -1])
        daily_noise    = random.uniform(0.008, 0.013)
        regime_bias    = 0.0
        early_reversal = True
    else:
        daily_target   = random.uniform(-120, 120)
        daily_noise    = random.uniform(0.004, 0.009)
        regime_bias    = 0.0
        early_reversal = random.random() < 0.4

    regimes = _build_regime_schedule(day_type, daily_target, early_reversal)

    ticks = []
    spot = start_spot
    momentum = 0.0
    momentum_decay = 0.92
    vix = random.uniform(BASE_VIX - 2.0, BASE_VIX + 4.0)

    current_ts = 0.0
    session_end = 6 * 3600 + 15 * 60  # 375 minutes

    regime_idx = 0
    current_regime = regimes[0]

    while current_ts < session_end:
        mins_offset = current_ts / 60
        hour = 9 + int((15 * 60 + current_ts) // 3600)
        minute = int(((15 * 60 + current_ts) % 3600) / 60)

        if regime_idx + 1 < len(regimes) and mins_offset >= regimes[regime_idx + 1][0]:
            regime_idx += 1
            current_regime = regimes[regime_idx]

        reg_start, reg_dur, reg_drift, reg_noise_mult = current_regime

        lunch_factor = lunch_vol_factor(hour, minute)
        open_boost = max(1.0, 2.5 - mins_offset / 15) if mins_offset < 30 else 1.0
        close_boost = 1.0
        if hour >= 14 and hour < 15:
            close_boost = 1.0 + (mins_offset - 330) / 100

        vol_factor = lunch_factor * open_boost * close_boost * reg_noise_mult

        # VIX decay through session, spikes on moves
        vix_target = BASE_VIX * (1.0 - 0.12 * (mins_offset / 375))
        vix = vix * 0.999 + vix_target * 0.001

        tick_dt = random.uniform(0.25, 0.35)
        annual_vol = (vix / 100) * vol_factor
        per_tick_vol = annual_vol * spot / math.sqrt(252 * 375 * 60 / tick_dt)

        drift_per_sec = reg_drift / 60.0
        drift_per_tick = drift_per_sec * tick_dt

        momentum = momentum * momentum_decay + norm(0, per_tick_vol * 0.3)
        noise = norm(0, per_tick_vol * 0.7)
        dspot = drift_per_tick + momentum + noise

        # Mean reversion on extreme moves
        drift_from_open = spot - start_spot
        if abs(drift_from_open) > 600:
            dspot -= drift_from_open * 0.0003

        spot = max(18000, min(30000, spot + dspot))

        # VIX spikes on big drops, compresses on rallies
        if dspot < -2.0:
            vix = min(40, vix + abs(dspot) * 0.12)
        elif dspot > 2.0:
            vix = max(10, vix - dspot * 0.04)

        ticks.append((current_ts, round(spot, 2), round(vix, 2)))
        current_ts += tick_dt

    return ticks


def build_option_chain(
    spot: float, atm: float, time_to_expiry_years: float,
    atm_iv: float, risk_free: float = 0.065, session_minute: float = 0.0
) -> Dict:
    strikes_data = {}

    for offset in range(-8, 9):
        strike = atm + offset * STRIKE_STEP

        ce_iv = get_iv_for_strike(atm_iv, spot, strike, is_put=False)
        pe_iv = get_iv_for_strike(atm_iv, spot, strike, is_put=True)

        ce_price = bs_option_price(spot, strike, time_to_expiry_years, risk_free, ce_iv, 'call')
        pe_price = bs_option_price(spot, strike, time_to_expiry_years, risk_free, pe_iv, 'put')

        ce_noise = norm(0, max(0.05, ce_price * 0.002))
        pe_noise = norm(0, max(0.05, pe_price * 0.002))
        ce_price = max(0.05, ce_price + ce_noise)
        pe_price = max(0.05, pe_price + pe_noise)

        atm_dist = abs(strike - atm) / STRIKE_STEP
        ce_spread = max(0.25, 0.5 + atm_dist * 0.4)
        pe_spread = max(0.25, 0.5 + atm_dist * 0.45)

        oi_base = random.uniform(3_000_000, 8_000_000)
        oi_decay = math.exp(-0.3 * abs(offset))
        round_bonus = 1.5 if (strike % 500 == 0) else (1.2 if (strike % 250 == 0) else 1.0)
        ce_oi = int(oi_base * oi_decay * round_bonus * random.uniform(0.8, 1.2))
        pe_oi = int(oi_base * oi_decay * round_bonus * random.uniform(0.85, 1.3))

        ce_vol = int(random.uniform(500, 3000) * oi_decay)
        pe_vol = int(random.uniform(500, 3500) * oi_decay)

        strikes_data[f"[{int(strike)}, 'call']"] = {
            "oi": ce_oi, "ltp": round(ce_price, 2), "vol": ce_vol,
            "bid": round(max(0.05, ce_price - ce_spread), 2),
            "ask": round(ce_price + ce_spread, 2),
        }
        strikes_data[f"[{int(strike)}, 'put']"] = {
            "oi": pe_oi, "ltp": round(pe_price, 2), "vol": pe_vol,
            "bid": round(max(0.05, pe_price - pe_spread), 2),
            "ask": round(pe_price + pe_spread, 2),
        }

    return strikes_data


def generate_hawk_data():
    print("=" * 70)
    print("  HAWK DATA GEN v3 — Ultra-Realistic NIFTY HF Simulator")
    print("  NIFTY Spot: ~22,800 | VIX: ~17-27 | Weekly Expiry: Tuesday")
    print("  Output: Streaming JSONL (one snapshot per line)")
    print("=" * 70)

    start_date = datetime(2026, 3, 2)  # Monday
    trading_days = generate_trading_days(start_date, 10)

    expiry_days = {d for d in trading_days if d.weekday() == 1}

    print(f"  Trading days: {len(trading_days)}")
    print(f"  Expiry days (Tuesdays): {[d.strftime('%d-%b') for d in sorted(expiry_days)]}")
    print()

    filename = "hawk_hf_data_10days.jsonl"
    total_ticks = 0
    prev_close = NIFTY_BASE
    futures_premium_base = 30.0

    with open(filename, 'w') as f:
        # Write metadata as first line
        metadata = {
            "_type": "metadata",
            "nifty_base": NIFTY_BASE,
            "vix_base": BASE_VIX,
            "total_days": len(trading_days),
            "generator_version": "v3_ultra_realistic",
            "date_range": f"{trading_days[0].strftime('%Y-%m-%d')} to {trading_days[-1].strftime('%Y-%m-%d')}",
        }
        f.write(json.dumps(metadata, separators=(',', ':')) + '\n')

        for day_idx, day in enumerate(trading_days):
            day_type = pick_day_type()
            is_expiry = day in expiry_days
            is_monday = day.weekday() == 0

            days_to_expiry = None
            for ed in sorted(expiry_days):
                if ed >= day:
                    days_to_expiry = (ed - day).days
                    break
            if days_to_expiry is None:
                days_to_expiry = 5

            sessions_left = max(0.25, days_to_expiry + 0.5)
            time_to_expiry_years = sessions_left / 252

            # Gap open
            if day_type in ("GAP_TREND", "GAP_FILL"):
                gap_size = random.uniform(80, 220) * random.choice([1, -1])
            elif is_monday:
                gap_size = norm(0, 80)
            else:
                gap_size = norm(0, 40)

            gap_size = gap_size - 15 if random.random() < 0.55 else gap_size

            open_price = round(prev_close + gap_size, 2)

            if is_expiry:
                open_iv = random.uniform(0.15, 0.24)
            else:
                open_iv = BASE_VIX / 100 * random.uniform(0.9, 1.2)

            print(f"  Day {day_idx+1}: {day.strftime('%Y-%m-%d %a')} | "
                  f"Type={day_type:15s} | Gap={gap_size:+.0f} | "
                  f"Open={open_price:.0f} | "
                  f"{'EXPIRY' if is_expiry else f'DTE={days_to_expiry}'}")

            raw_ticks = generate_intraday_spot_path(open_price, day_type, prev_close)

            session_start = day.replace(hour=9, minute=15, second=0, microsecond=0)
            day_tick_count = 0

            fut_premium = futures_premium_base * (1.0 - 0.2 * (days_to_expiry == 0))
            pcr = random.uniform(0.88, 1.12)

            for tick_sec, spot, vix in raw_ticks:
                ts = session_start.timestamp() + tick_sec
                minute_of_session = tick_sec / 60.0

                fut_premium = max(0, fut_premium * 0.99995 + norm(0, 0.02))
                futures = spot + fut_premium
                atm = round(spot / STRIKE_STEP) * STRIKE_STEP

                # IV evolves
                if day_tick_count > 0:
                    iv_decay = 1.0 - 0.0001 * (minute_of_session / 375)
                    iv_noise = norm(0, 0.002)
                    open_iv = max(0.08, open_iv * iv_decay + iv_noise)

                session_progress = minute_of_session / 375
                effective_tte = time_to_expiry_years * (1 - session_progress * 0.5)
                if is_expiry:
                    effective_tte = max(0.0002, time_to_expiry_years * (1 - session_progress * 0.98))

                strikes = build_option_chain(spot, atm, effective_tte, open_iv, risk_free=0.065,
                                             session_minute=minute_of_session)

                atm_ce_key = f"[{int(atm)}, 'call']"
                atm_pe_key = f"[{int(atm)}, 'put']"
                atm_ce_ltp = strikes.get(atm_ce_key, {}).get("ltp", 0.0)
                atm_pe_ltp = strikes.get(atm_pe_key, {}).get("ltp", 0.0)

                pcr = max(0.65, min(1.65, pcr + norm(0, 0.003)))

                total_ce_oi = sum(v["oi"] for k, v in strikes.items() if "'call'" in k)
                total_pe_oi = sum(v["oi"] for k, v in strikes.items() if "'put'" in k)

                is_clean = random.random() > 0.01

                snapshot = {
                    "ts":           ts,
                    "spot":         round(spot, 2),
                    "futures":      round(futures, 2),
                    "atm":          float(atm),
                    "ce_ltp":       round(atm_ce_ltp, 2),
                    "pe_ltp":       round(atm_pe_ltp, 2),
                    "total_ce_oi":  round(total_ce_oi, 0),
                    "total_pe_oi":  round(total_pe_oi, 0),
                    "pcr":          round(pcr, 3),
                    "vix":          round(vix, 2),
                    "is_clean":     is_clean,
                    "strikes":      strikes,
                    "_day_type":    day_type,
                    "_dte":         days_to_expiry,
                }

                f.write(json.dumps(snapshot, separators=(',', ':')) + '\n')
                day_tick_count += 1

            if raw_ticks:
                prev_close = raw_ticks[-1][1]  # last spot

            total_ticks += day_tick_count
            close_px = raw_ticks[-1][1] if raw_ticks else open_price
            day_range = max(t[1] for t in raw_ticks) - min(t[1] for t in raw_ticks) if raw_ticks else 0
            print(f"           Open={open_price:.0f} | Close={close_px:.0f} | "
                  f"Range={day_range:.0f}pt | Ticks={day_tick_count:,}")

    print()
    print("=" * 70)
    print("  DATA GEN v3 SUMMARY")
    print("=" * 70)
    print(f"  Total ticks:   {total_ticks:,}")
    print(f"  Days:          {len(trading_days)}")
    print(f"  Avg ticks/day: {total_ticks // len(trading_days):,}")
    print(f"  Format:        JSONL (streaming, one snapshot per line)")
    print(f"  Output file:   {filename}")
    print("=" * 70)


if __name__ == "__main__":
    generate_hawk_data()
