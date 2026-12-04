"""Strict binary verifier for Phase II RLVR (GRPO) with anti-reward-hacking checks."""

import re

from scripts.run_phase1_reasoning import parse_int_token, truncate_completion

FINAL_LINE_RE = re.compile(r'(?im)^FINAL:\s*([+-]?[0-9][0-9,_]{0,18})\s*$')
ANY_FINAL_MARKER_RE = re.compile(r'(?im)^FINAL:')


def verify_rlvr_response(response, expected):
    """Return strict binary RLVR verification result (1.0 iff clean single FINAL: <int> matches expected).

    Adversarial hardening:
    - Rejects hallucinated new questions ('\\nQuestion:') appearing before the FINAL line.
    - Rejects multiple FINAL: lines (shotgun guessing).
    - Rejects trailing non-whitespace text on or after the FINAL: <int> line.
    - Rejects non-integer, float, NaN, or overflow values.
    """
    if not isinstance(response, str) or not response.strip():
        return {'reward': 0.0, 'parsed': None, 'parse_valid': False, 'reason': 'empty'}

    # Detect prompt-injection / self-posed-question before FINAL
    q_match = re.search(r'(?m)^\s*Question:', response)
    f_first = ANY_FINAL_MARKER_RE.search(response)
    if q_match and (f_first is None or q_match.start() < f_first.start()):
        return {'reward': 0.0, 'parsed': None, 'parse_valid': False, 'reason': 'question_before_final'}

    # Cut cleanly at '\nQuestion:' only if it occurs AFTER a valid FINAL line (from raw stopping overlap)
    body = response.split('\nQuestion:', 1)[0]

    all_markers = ANY_FINAL_MARKER_RE.findall(body)
    if len(all_markers) == 0:
        return {'reward': 0.0, 'parsed': None, 'parse_valid': False, 'reason': 'missing_final'}
    if len(all_markers) > 1:
        return {'reward': 0.0, 'parsed': None, 'parse_valid': False, 'reason': 'multiple_final_lines'}

    non_empty = [ln.strip() for ln in body.splitlines() if ln.strip()]
    if not non_empty:
        return {'reward': 0.0, 'parsed': None, 'parse_valid': False, 'reason': 'empty'}
    last_line = non_empty[-1]
    m = FINAL_LINE_RE.fullmatch(last_line)
    if not m:
        return {'reward': 0.0, 'parsed': None, 'parse_valid': False, 'reason': 'malformed_or_trailing_text'}

    parsed = parse_int_token(m.group(1))
    if parsed is None:
        return {'reward': 0.0, 'parsed': None, 'parse_valid': False, 'reason': 'invalid_integer'}

    correct = (parsed == expected)
    return {
        'reward': 1.0 if correct else 0.0,
        'parsed': parsed,
        'parse_valid': True,
        'reason': 'correct' if correct else 'wrong_answer',
    }


def score_raw_completion(raw_decoded_text, expected):
    """Apply raw_cot stop truncation and run strict binary RLVR verification."""
    trimmed, hit_stop = truncate_completion(raw_decoded_text, 'raw_cot')
    ver = verify_rlvr_response(trimmed, expected)
    ver['trimmed'] = trimmed
    ver['hit_stop'] = hit_stop
    return ver
