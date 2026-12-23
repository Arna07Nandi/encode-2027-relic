"""Domain rules and hard constraints for EnCode 2027 ("Spend It Right").

Rate card (rupees per post, by subscriber count):
  < 10,000          -> 5,000
  10,000..49,999    -> 12,000
  50,000..249,999   -> 40,000
  250,000..999,999  -> 120,000
  >= 1,000,000      -> 300,000

Hard spending-plan constraints (``validate_spending_plan``):
  1. Total spend <= budget.
  2. At least 4 backed creators (posts > 0).
  3. At most 2 backed creators with >= 1,000,000 subscribers.
  4. 0 <= posts <= 3 per creator, integers only.
  5. Per-creator spend <= 0.35 * budget.

The 35% cap is kept as an exact rational (7/20) so budget checks do not
suffer from binary floating-point rounding.
"""

import math
from collections.abc import Mapping
from fractions import Fraction

RATE_CARD = (
    (0, 9_999, 5_000),
    (10_000, 49_999, 12_000),
    (50_000, 249_999, 40_000),
    (250_000, 999_999, 120_000),
    (1_000_000, None, 300_000),
)

DEFAULT_BUDGET = 1_000_000
MAX_POSTS_PER_CREATOR = 3
MIN_BACKED_CREATORS = 4
MEGA_SUBSCRIBER_THRESHOLD = 1_000_000
MAX_MEGA_CREATORS = 2
MAX_CREATOR_BUDGET_FRACTION = Fraction(35, 100)


def _plain_number(value):
    """Return an int when the Fraction is integral, otherwise a float."""
    fraction = Fraction(value)
    if fraction.denominator == 1:
        return int(fraction)
    return float(fraction)


def _validate_subscribers(subscribers):
    if isinstance(subscribers, bool) or not isinstance(subscribers, int):
        raise ValueError(f"subscribers must be an integer, got {subscribers!r}")
    if subscribers < 0:
        raise ValueError(f"subscribers must be >= 0, got {subscribers}")
    return subscribers


def _validate_budget(budget):
    if isinstance(budget, bool) or not isinstance(budget, (int, float)):
        raise ValueError(f"budget must be a number, got {budget!r}")
    if not math.isfinite(float(budget)):
        raise ValueError(f"budget must be finite, got {budget!r}")
    if budget <= 0:
        raise ValueError(f"budget must be > 0, got {budget!r}")
    return budget


def price_per_post(subscribers: int) -> int:
    """Return the rate-card price of one post for a subscriber count."""
    count = _validate_subscribers(subscribers)
    for low, high, price in RATE_CARD:
        if high is None:
            if count >= low:
                return price
        elif low <= count <= high:
            return price
    raise ValueError(f"No rate card band for subscribers={subscribers!r}")


def creator_spend_cap(budget=DEFAULT_BUDGET):
    """Return the exact per-creator cap (0.35 * budget) as a Fraction."""
    value = _validate_budget(budget)
    return MAX_CREATOR_BUDGET_FRACTION * Fraction(str(value))


def _violation(rule, message, creator_id=None, details=None):
    return {
        "rule": rule,
        "message": message,
        "creator_id": creator_id,
        "details": details or {},
    }


def validate_spending_plan(allocations, creator_subs, budget=DEFAULT_BUDGET):
    """Validate a spending plan against every hard rule.

    Args:
        allocations: Mapping creator_id -> posts allocated (integers 0..3).
        creator_subs: Mapping creator_id -> subscriber count (int >= 0).
        budget: Campaign budget (default 1,000,000).

    Returns:
        A list of violation dicts; empty when the plan is valid. Each dict
        has keys ``rule``, ``message``, ``creator_id`` (None for global
        rules), and ``details``.
    """
    if not isinstance(allocations, Mapping):
        raise ValueError("allocations must be a mapping of creator_id -> posts")
    if not isinstance(creator_subs, Mapping):
        raise ValueError("creator_subs must be a mapping of creator_id -> subscribers")
    _validate_budget(budget)
    cap = creator_spend_cap(budget)
    budget_exact = Fraction(str(budget))
    for subscribers in creator_subs.values():
        _validate_subscribers(subscribers)

    violations = []
    total_spend = 0
    backed_ids = []
    mega_backed_ids = []

    for raw_cid in sorted(allocations, key=str):
        cid = str(raw_cid)
        posts = allocations[raw_cid]
        if isinstance(posts, bool) or not isinstance(posts, int):
            violations.append(
                _violation(
                    "posts_not_integer",
                    f"Creator {cid} allocation must be an integer, got {posts!r}",
                    creator_id=cid,
                    details={"posts": repr(posts)},
                )
            )
            continue
        if posts < 0 or posts > MAX_POSTS_PER_CREATOR:
            violations.append(
                _violation(
                    "posts_out_of_range",
                    f"Creator {cid} posts must be in [0, {MAX_POSTS_PER_CREATOR}], got {posts}",
                    creator_id=cid,
                    details={
                        "posts": posts,
                        "min_posts": 0,
                        "max_posts": MAX_POSTS_PER_CREATOR,
                    },
                )
            )
        if raw_cid not in creator_subs:
            violations.append(
                _violation(
                    "unknown_creator",
                    f"Creator {cid} has an allocation but no subscriber count",
                    creator_id=cid,
                    details={"posts": posts},
                )
            )
            continue
        subscribers = creator_subs[raw_cid]
        price = price_per_post(subscribers)
        if posts <= 0:
            continue
        spend = posts * price
        total_spend += spend
        backed_ids.append(cid)
        if subscribers >= MEGA_SUBSCRIBER_THRESHOLD:
            mega_backed_ids.append(cid)
        if Fraction(spend, 1) > cap:
            violations.append(
                _violation(
                    "creator_cap_exceeded",
                    f"Creator {cid} spend {spend} exceeds 35% cap {_plain_number(cap)}",
                    creator_id=cid,
                    details={
                        "spend": spend,
                        "cap": _plain_number(cap),
                        "budget": budget,
                        "subscribers": subscribers,
                        "price_per_post": price,
                    },
                )
            )

    if Fraction(total_spend, 1) > budget_exact:
        violations.append(
            _violation(
                "budget_exceeded",
                f"Total spend {total_spend} exceeds budget {budget}",
                details={"total_spend": total_spend, "budget": budget},
            )
        )
    if len(backed_ids) < MIN_BACKED_CREATORS:
        violations.append(
            _violation(
                "min_backed_creators",
                f"Backed creators {len(backed_ids)} is below minimum {MIN_BACKED_CREATORS}",
                details={
                    "backed_creators": len(backed_ids),
                    "required": MIN_BACKED_CREATORS,
                },
            )
        )
    if len(mega_backed_ids) > MAX_MEGA_CREATORS:
        violations.append(
            _violation(
                "max_mega_creators",
                f"Backed mega creators {len(mega_backed_ids)} exceeds maximum {MAX_MEGA_CREATORS}",
                details={
                    "mega_backed_creators": len(mega_backed_ids),
                    "allowed": MAX_MEGA_CREATORS,
                    "creator_ids": sorted(mega_backed_ids),
                },
            )
        )
    return violations
