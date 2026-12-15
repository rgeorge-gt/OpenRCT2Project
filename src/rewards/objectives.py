"""Scenario-aware reward components for the OpenRCT2 RL project.

This module never mutates game state. Values are supplied by a validated
observation adapter. Criteria being met now is NOT the same as an official
scenario victory (which may require reaching a deadline).
"""

from dataclasses import dataclass
from typing import Literal


GoalKind = Literal["guests_and_rating", "monthly_ride_ticket_income"]


@dataclass(frozen=True)
class ScenarioGoal:
    name: str
    kind: GoalKind
    guest_target: int | None = None
    rating_target: int | None = None
    monthly_ticket_target_raw: int | None = None
    # Descriptive; checked by the game or episode evaluator.
    deadline: str | None = None  


@dataclass(frozen=True)
class ParkMetrics:
    cash_raw: int
    guests: int
    rating: int
    # Mean guest happiness: only populate after the guest-data pipeline is validated.
    happiness: float | None = None
    # Must represent a COMPLETED month's ride-TICKET REVENUE, not park cash or profit.
    completed_month_ticket_revenue_raw: int | None = None


@dataclass(frozen=True)
class RewardWeights:
    goal_progress: float = 8.0
    cash_change: float = 0.2    # Prototype proxy, NOT accounting profit.
    guest_change: float = 0.2
    rating_change: float = 0.2
    happiness_change: float = 0.0  # Enable only with validated measurements.


CRAZY_CASTLE = ScenarioGoal(
    name="Crazy Castle",
    kind="guests_and_rating",
    guest_target=1_500,
    rating_target=600,
    deadline="end of October, Year 4",
)

# The financial target is deliberately not hard-coded in raw bridge units until
# we verify the unit conversion and monthly finance field against the game UI.
DUSTY_GREENS = ScenarioGoal(
    name="Dusty Greens",
    kind="monthly_ride_ticket_income",
    deadline=None,
)


def goal_status(goal: ScenarioGoal, metrics: ParkMetrics) -> dict:
    """Return numerical progress toward the scenario's required conditions.

    'criteria_met_now' means thresholds hold for this snapshot only. The actual
    scenario win may occur at a specific in-game date or on a periodic check.
    """
    if goal.kind == "guests_and_rating":
        if not goal.guest_target or not goal.rating_target:
            raise ValueError("A guest/rating goal requires both positive targets")
        guest_fraction = max(0.0, metrics.guests / goal.guest_target)
        rating_fraction = max(0.0, metrics.rating / goal.rating_target)
        progress = min(1.0, guest_fraction, rating_fraction)
        met = metrics.guests >= goal.guest_target and metrics.rating >= goal.rating_target
        gaps = {
            "missing_guests": max(0, goal.guest_target - metrics.guests),
            "missing_rating": max(0, goal.rating_target - metrics.rating),
        }
    elif goal.kind == "monthly_ride_ticket_income":
        if goal.monthly_ticket_target_raw is None or goal.monthly_ticket_target_raw <= 0:
            raise ValueError("Monthly ticket target in VERIFIED raw units is required")
        revenue = metrics.completed_month_ticket_revenue_raw
        if revenue is None:
            raise ValueError("Completed-month ride ticket revenue has not been measured")
        progress = min(1.0, max(0.0, revenue / goal.monthly_ticket_target_raw))
        met = revenue >= goal.monthly_ticket_target_raw
        gaps = {"missing_ticket_revenue_raw": max(0, goal.monthly_ticket_target_raw - revenue)}
    else:
        raise ValueError(f"Unsupported scenario objective: {goal.kind}")

    return {
        "scenario": goal.name,
        "objective_kind": goal.kind,
        "progress": progress,
        "criteria_met_now": met,
        "officially_won": None,  # Must be supplied by the game's scenario-status telemetry.
        "deadline": goal.deadline,
        **gaps,
    }


def calculate_reward(
    before: ParkMetrics,
    after: ParkMetrics,
    goal: ScenarioGoal,
    weights: RewardWeights = RewardWeights(),
) -> tuple[float, dict]:
    """Return shaped training reward and transparent component diagnostics.

    Goal-progress reward stops at 100%; secondary metrics still distinguish
    agents that exceed the scenario's minimum conditions. Changes (not levels)
    prevent granting the same park rating or guest count reward every step.
    """
    prior = goal_status(goal, before)
    current = goal_status(goal, after)

    if weights.happiness_change:
        if before.happiness is None or after.happiness is None:
            raise ValueError("Cannot reward guest happiness before validating its telemetry")
        happiness_delta = (after.happiness - before.happiness) / 25.0
    else:
        happiness_delta = 0.0

    components = {
        "scenario_progress": weights.goal_progress * (current["progress"] - prior["progress"]),
        "cash_proxy": weights.cash_change * (after.cash_raw - before.cash_raw) / 1000.0,
        "guest_growth": weights.guest_change * (after.guests - before.guests) / 100.0,
        "park_rating": weights.rating_change * (after.rating - before.rating) / 100.0,
        "guest_happiness": weights.happiness_change * happiness_delta,
    }
    reward = float(sum(components.values()))
    return reward, {
        "components": components,
        "goal_status": current,
        "cash_change_raw": after.cash_raw - before.cash_raw,
        "guests_change": after.guests - before.guests,
        "rating_change": after.rating - before.rating,
    }


@dataclass(frozen=True)
class EconomicWeights:
    """Relative weights for a short-horizon, constrained economic benchmark."""
    operating_profit: float = 1.0
    happiness_change: float = 0.2
    attendance_change: float = 0.05
    rating_change: float = 0.10
    low_happiness: float = 0.75
    low_rating: float = 0.50
    minimum_happiness: float = 170.0  # 0..255 native guest happiness
    minimum_rating: int = 600


def calculate_economic_reward(before: dict, after: dict,
                              weights: EconomicWeights = EconomicWeights()) -> tuple[float, dict]:
    """Reward actual *signed native expenditure-ledger* operating net movement.

    Excludes debt/loan financing, interest, ride construction, land and
    landscaping from the operating metric. We report excluded amounts
    separately; this is an explicit management-accounting definition.
    """
    from bridge.finance import operating_change
    if before.get('finance') is None or after.get('finance') is None:
        raise ValueError('Economic optimization requires verified native finance telemetry')
    delta = operating_change(before['finance'], after['finance'])
    b_h = before['guest_happiness']['mean_happiness']
    a_h = after['guest_happiness']['mean_happiness']
    if b_h is None or a_h is None:
        raise ValueError('Cannot optimize happiness without an in-park guest sample')
    components = {
        'operating_profit': weights.operating_profit * delta['operating_profit_raw'] / 1000.0,
        'happiness_change': weights.happiness_change * (a_h - b_h) / 25.0,
        'attendance_change': weights.attendance_change * (after['guests'] - before['guests']) / 100.0,
        'rating_change': weights.rating_change * (after['rating'] - before['rating']) / 100.0,
        'happiness_constraint': -weights.low_happiness * max(0, weights.minimum_happiness-a_h) / 25.0,
        'rating_constraint': -weights.low_rating * max(0, weights.minimum_rating-after['rating']) / 100.0,
    }
    return float(sum(components.values())), {
        'components': components, **delta,
        'guest_happiness': a_h, 'happiness_threshold_met': a_h >= weights.minimum_happiness,
        'park_rating_threshold_met': after['rating'] >= weights.minimum_rating,
        'mode': 'economic_2_month',
        'native_scenario_success': after['scenario_status'] == 'completed',
    }

@dataclass(frozen=True)
class ScenarioSignWeights:
    """Directional, scenario-first reward; weights are *reward points*, not money.

    The money-related thresholds use OpenRCT2's raw units.  The profit rate
    is normalized to 1024 simulation ticks for comparison across steps.
    """
    guests: float = 2.0
    rating: float = 2.0
    happiness: float = 1.0
    debt_adjusted_cash: float = 0.5
    operating_profit_rate: float = 0.25
    guest_deadband: float = 0.0
    rating_deadband: float = 0.0
    happiness_deadband: float = 0.5  # native 0..255 happiness scale
    cash_deadband_raw: float = 5.0
    profit_rate_deadband_raw_per_1024_ticks: float = 0.5
    borrowing_penalty_per_1000_raw: float = 0.5
    # Small magnitude shaping complements the +/-2 signs: +100 guests is
    # worth more than +1 guest, without overpowering scenario priority.
    guest_progress_scale: float = 0.25
    rating_progress_scale: float = 0.25
    guest_progress_unit: float = 100.0
    rating_progress_unit: float = 25.0
    min_happiness: float = 170.0
    happiness_floor_penalty: float = 0.5
    rating_threshold_bonus: float = 5.0
    guest_threshold_bonus: float = 20.0
    native_victory_bonus: float = 10000.0
    native_failure_penalty: float = 10000.0


def _direction(delta: float, deadband: float) -> int:
    """Direction of meaningful change; tiny fluctuations get zero."""
    if delta > deadband:
        return 1
    if delta < -deadband:
        return -1
    return 0


def calculate_scenario_sign_reward(
    before: dict,
    after: dict,
    *,
    ticks_advanced: int,
    previous_profit_rate_raw_per_1024_ticks: float | None,
    weights: ScenarioSignWeights = ScenarioSignWeights(),
    guest_target: int = 1500,
    rating_target: int = 600,
    rating_milestone_available: bool = True,
    guest_milestone_available: bool = True,
) -> tuple[float, dict]:
    """Scenario-first weighted sign reward from actual, observed game changes.

    Never credits borrowed cash as wealth.  Loan growth also receives a
    separate negative penalty.  Profit-rate direction compares *successive*
    intervals, not cumulative profit with itself; the first step receives
    zero profit-rate-direction reward because there is no prior interval.
    Native victory/failure bonuses only apply to a new engine-reported terminal
    status.  Short-horizon truncation never masquerades as scenario victory.
    """
    from bridge.finance import operating_change

    if before.get('finance') is None or after.get('finance') is None:
        raise ValueError('Scenario-sign reward requires native finance export for rate calculation')
    if ticks_advanced <= 0:
        raise ValueError('ticks_advanced must be positive')
    if guest_target <= 0 or rating_target <= 0:
        raise ValueError('guest_target and rating_target must be positive')
    before_happiness = before['guest_happiness']['mean_happiness']
    after_happiness = after['guest_happiness']['mean_happiness']
    if before_happiness is None or after_happiness is None:
        raise ValueError('Scenario-sign reward requires measured in-park guest happiness')

    accounting = operating_change(before['finance'], after['finance'])
    interval_profit_raw = float(accounting['operating_profit_raw'])
    rate = interval_profit_raw * (1024.0 / ticks_advanced)
    loan_delta = float(after['bank_loan'] - before['bank_loan'])
    prior_equity = float(before['cash'] - before['bank_loan'])
    current_equity = float(after['cash'] - after['bank_loan'])
    guest_delta = float(after['guests'] - before['guests'])
    happiness_delta = float(after_happiness - before_happiness)
    # Reaching/maintaining the rating gate is useful; excess rating above
    # the scenario requirement is not an infinite source of reward.
    prior_gate_rating = min(float(before['rating']), float(rating_target))
    current_gate_rating = min(float(after['rating']), float(rating_target))
    gate_rating_delta = current_gate_rating - prior_gate_rating

    components = {
        'guest_count_direction': weights.guests * _direction(guest_delta, weights.guest_deadband),
        'park_rating_direction': weights.rating * _direction(gate_rating_delta, weights.rating_deadband),
        'guest_happiness_direction': weights.happiness * _direction(happiness_delta, weights.happiness_deadband),
        'debt_adjusted_cash_direction': weights.debt_adjusted_cash * _direction(
            current_equity - prior_equity, weights.cash_deadband_raw),
        'operating_profit_rate_direction': (
            weights.operating_profit_rate * _direction(
                rate - previous_profit_rate_raw_per_1024_ticks,
                weights.profit_rate_deadband_raw_per_1024_ticks)
            if previous_profit_rate_raw_per_1024_ticks is not None else 0.0),
        'new_borrowing_penalty': -weights.borrowing_penalty_per_1000_raw * max(0.0, loan_delta) / 1000.0,
        'guest_progress_shaping': weights.guest_progress_scale * max(-1.0, min(1.0, guest_delta / weights.guest_progress_unit)),
        'rating_progress_shaping': weights.rating_progress_scale * max(-1.0, min(1.0, gate_rating_delta / weights.rating_progress_unit)),
        'happiness_floor_penalty': -weights.happiness_floor_penalty * max(0.0, weights.min_happiness - after_happiness) / 25.0,
        'rating_threshold_bonus': (weights.rating_threshold_bonus if
             rating_milestone_available and before['rating'] < rating_target <= after['rating'] else 0.0),
        'guest_threshold_bonus': (weights.guest_threshold_bonus if
             guest_milestone_available and before['guests'] < guest_target <= after['guests'] else 0.0),
        'native_victory_bonus': (weights.native_victory_bonus if
             before['scenario_status'] != 'completed' and after['scenario_status'] == 'completed' else 0.0),
        'native_failure_penalty': (-weights.native_failure_penalty if
             before['scenario_status'] != 'failed' and after['scenario_status'] == 'failed' else 0.0),
    }
    reward = float(sum(components.values()))
    return reward, {
        'mode': 'scenario_weighted_sign',
        'components': components,
        **accounting,
        'operating_profit_rate_raw_per_1024_ticks': rate,
        'previous_operating_profit_rate_raw_per_1024_ticks': previous_profit_rate_raw_per_1024_ticks,
        'guest_delta': guest_delta,
        'rating_gate_delta': gate_rating_delta,
        'happiness_delta': happiness_delta,
        'loan_delta_raw': loan_delta,
        'debt_adjusted_cash_before_raw': prior_equity,
        'debt_adjusted_cash_after_raw': current_equity,
        'happiness_threshold_met': after_happiness >= weights.min_happiness,
        'park_rating_threshold_met': after['rating'] >= rating_target,
        'native_scenario_success': after['scenario_status'] == 'completed',
    }
