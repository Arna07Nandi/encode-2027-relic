"""Deterministic grounded campaign memo and strict numeric fact verifier."""

import math
import re

_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _norm(token):
    text = str(token).replace(",", "").strip()
    if text.startswith("+"):
        text = text[1:]
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if text in ("", "-", "-0"):
        text = "0"
    return text


def _add_number(value, allowed):
    number = float(value)
    if not math.isfinite(number):
        return
    allowed.add(_norm(str(value)))
    for nd in (0, 1, 2, 3, 4):
        allowed.add(_norm(f"{number:.{nd}f}"))


def _collect(item, allowed):
    if item is None or isinstance(item, bool):
        return
    if isinstance(item, (int, float)):
        _add_number(item, allowed)
    elif isinstance(item, str):
        for token in _NUM_RE.findall(item):
            allowed.add(_norm(token))
    elif isinstance(item, dict):
        for key, value in item.items():
            _collect(str(key), allowed)
            _collect(value, allowed)
    elif isinstance(item, (list, tuple, set)):
        for value in item:
            _collect(value, allowed)


def collect_allowed_numbers(payload):
    allowed = set()
    _collect(payload, allowed)
    return allowed


def find_ungrounded_numbers(text, allowed_numbers):
    allowed = set()
    if isinstance(allowed_numbers, (set, list, tuple, frozenset)):
        for item in allowed_numbers:
            if isinstance(item, str):
                allowed.add(_norm(item))
                for token in _NUM_RE.findall(item):
                    allowed.add(_norm(token))
            else:
                _collect(item, allowed)
    else:
        _collect(allowed_numbers, allowed)
    bad = []
    for token in _NUM_RE.findall(str(text)):
        if _norm(token) not in allowed and token not in bad:
            bad.append(token)
    return bad


def verify_grounded_numbers(text, allowed_numbers):
    """Return True only when every number in text is in allowed_numbers."""
    return not find_ungrounded_numbers(text, allowed_numbers)


def _fmt(value, nd=2):
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return f"{float(value):.{nd}f}"


def _template(payload):
    p = payload
    lines = []
    add = lines.append
    scope = p.get("scope") or {}
    add("Grounded Campaign Memo")
    add(f"Plan date: {p['plan_date']}. Brief: {p['brief_text']}.")
    add(f"Budget: {_fmt(p['budget'])} INR. Risk aversion: {_fmt(p['risk_aversion'])}.")
    add(
        "Scope: final_test locked; seen history cutoff "
        f"{scope.get('history_cutoff_utc')}, tuning_end {scope.get('tuning_end_utc')}."
    )
    add("Top rising topics:")
    for topic in p.get("top_rising_topics", []):
        add(
            f"- {topic['topic']}: predicted growth {_fmt(topic['predicted_growth'], 3)} "
            f"(log {_fmt(topic['predicted_log_growth'], 3)}); prev_4w {topic['prev_4w']} "
            f"vs prev_8w_to_4w {topic['prev_8w_to_4w']}."
        )
    add(
        f"Recommended MILP plan: {p['backed_creators']} backed creators, "
        f"{p['mega_creators']} mega creators, total spend {_fmt(p['total_spend'])} INR, "
        f"expected views {_fmt(p['expected_views'])} and downside "
        f"{_fmt(p['expected_downside_views'])}; violations {p['n_violations']}."
    )
    add("Backed creators:")
    backed = [c for c in p.get("creators", []) if c.get("posts", 0) > 0]
    if not backed:
        add("- none")
    for creator in backed:
        add(
            f"- {creator['creator_id']}: {creator['posts']} posts at "
            f"{creator['price_per_post']} INR each; expected views "
            f"{_fmt(creator['expected_views'])}; risk {_fmt(creator['risk_score'], 3)}; "
            f"flagged {creator['flagged']}; primary reason {creator['primary_reason']}."
        )
    base = p.get("baseline", {})
    add(
        f"Most-followed baseline: {base.get('backed_creators')} backed creators, "
        f"{base.get('mega_creators')} mega creators, total spend "
        f"{_fmt(base.get('total_spend'))} INR, expected views "
        f"{_fmt(base.get('expected_views', 0.0))} and downside "
        f"{_fmt(base.get('expected_downside_views', 0.0))}, "
        f"violations {base.get('n_violations')}."
    )
    add(
        "Expected lift vs Most-Followed baseline: "
        f"{_fmt(p.get('expected_lift_pct', 0.0))}%."
    )
    auditor = p.get("auditor", {})
    add(
        f"Auditor: enabled {auditor.get('enabled')}; scored {auditor.get('n_scored')} "
        f"creators, flagged {auditor.get('n_flagged')}, excluded "
        f"{auditor.get('n_excluded')}, clean risk p90 "
        f"{_fmt(auditor.get('clean_risk_p90'), 3)}."
    )
    flagged = [c for c in p.get("creators", []) if c.get("flagged")]
    if flagged:
        add("Flagged creator evidence:")
        for creator in flagged[:10]:
            evidence = creator.get("auditor_evidence") or {}
            add(f"- {creator['creator_id']}: {evidence.get('summary', 'no evidence')}")
    add(
        f"Eligible creators considered: {p['n_eligible_creators']}; rising topics listed: "
        f"{p['n_top_rising_topics']}."
    )
    add("Every figure above comes from deterministic Python model and MILP outputs.")
    return "\n".join(lines)


def generate_grounded_memo(payload, polish_hook=None):
    """Build the deterministic memo; optional LLM polish must pass verification."""
    allowed = collect_allowed_numbers(payload)
    deterministic = _template(payload)
    if not verify_grounded_numbers(deterministic, allowed):
        bad = find_ungrounded_numbers(deterministic, allowed)
        raise ValueError(f"Deterministic memo failed grounding verification: {bad[:5]}")
    text = deterministic
    fallback_used = False
    if polish_hook is not None:
        try:
            candidate = polish_hook(deterministic, payload)
        except Exception:
            candidate = None
        if isinstance(candidate, str) and candidate.strip() and verify_grounded_numbers(candidate, allowed):
            text = candidate.strip()
        else:
            fallback_used = True
    return {
        "text": text,
        "grounded": verify_grounded_numbers(text, allowed),
        "fallback_used": fallback_used,
    }


generate_campaign_memo = generate_grounded_memo
