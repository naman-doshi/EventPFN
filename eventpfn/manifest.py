"""The v9 prior manifest: every share and range of the generator lives in prior9.json (spec sections 3 and 6).

`shares` are tables that sum to 1; `params` are per-step probabilities, ranges and counts. Both go into the digest,
which is written into every checkpoint sidecar. A weight of zero removes a component.
"""
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "configs" / "prior10.json"

# kind per params key: prob, probs (dict of probs), ints (dict of positive ints), pint, frac (float in (0, 1]),
# prange (range inside [0, 1]), range (lo <= hi, floats), irange (lo <= hi, ints >= 0), special
_SCHEMA = {
    "real_bank": "prob", "horizon_one": "probs", "horizon_max": "ints", "horizon_min": "pint",
    "horizon_block": "prob", "interval_one": "probs", "interval_long_rows": "irange", "quantity_target": "prob",
    "drop_source": "prob", "lag_stale": "prob", "lag_stale_max_frac_short_period": "prob",
    "vol_better_measure": "prob", "vol_better_m_multiple": "range", "vol_m_range": "irange",
    "vol_ar_components": "pint", "derived_bg": "derived_bg", "lead_classes": "irange",
    "base_copy_exact_frac": "prob", "base_refit_days": "range",
    "band_own_error_factor": "range", "driver_halflife_hours": "range", "driver_strength": "prange",
    "driver_fast_halflife_rows_max": "pint", "calendar_dates_per_year": "irange", "own_share": "prange",
    "panel_keys": "irange", "panel_target_lag_rows": "irange", "innovation_sd_min_frac_of_seasonal_range": "prob",
    "long_hourly_max_rows": "pint", "subhourly_rows": "irange", "gap_max_days": "pint",
    "alert_forecast_age_hours": "range", "alert_threshold_quantile": "prange", "alert_tiers": "irange",
    "alert_subregions": "irange", "alert_reissue_daily": "prob", "shock_lead_hours": "range",
    "story_statements": "irange", "reversal_share": "prange", "chatter_max_touched_frac": "prob",
    "chatter_hidden_stream": "prob", "release_sign_kinds": "prob", "extraction_error_max": "prob",
    "extraction_misdate_max": "prob", "holiday_similarity": "prob", "holiday_min_window_days": "pint",
    "foresight_news_corr": "prange", "short_period_rows_daily": "pint", "long_period_rows_daily": "pint",
    "real_share_runs": "problist3",
}
_SCHEMA["shock_unannounced"] = "prob"  # spec gap, see above
_SCHEMA["label_cell_floor"] = "prob"  # 3.9
_SCHEMA["extraction_missing_max"] = "prob"  # Task 22 (21 Nov): statement-level missing, apart from mislabel/spurious
_SCHEMA["text_no_fields_share"] = "prob"  # Task 22 (21 Nov): streams whose claims state no size, direction, surprise or conf
_SCHEMA["text_kind_family_share"] = "prob"  # gate C (21 Nov): worlds whose kinds are variants of one family
_SCHEMA["text_kind_family_rho"] = "prange"  # gate C (21 Nov): the family's weight in a kind's centre
_SCHEMA["text_templated_kind_share"] = "prob"  # gate C (21 Nov): kinds whose statements state the kind's centre
_SCHEMA["text_no_thread_share"] = "prob"  # Task 22 (21 Nov): streams whose claims show no thread or role (bridged text)
_SCHEMA["extraction_mislabel_max"] = "prob"  # Task 22 (21 Nov): mislabel apart from spurious (AEMO 0.27, Task 34)
_SCHEMA["extraction_wrong_region_max"] = "prob"  # 21 Nov: a region-bearing statement names another region (Task 34)
_SCHEMA["parts"] = "parts"  # Task 3: parts per stochastic component (3.1 gives no count)
_SCHEMA["v8_series"] = "table"  # Task 3: v8 sample_world series constants, kept (3.3)
_SCHEMA["stage_rows"] = "stage_rows"  # Task 3: hourly and daily series lengths per stage (v8 STAGE_N)
_SCHEMA["learners"] = "table"  # Task 6: walk-forward learner constants and ranges (3.4 gives none)
_SCHEMA["bank"] = "bank"  # Task 20: base bank forecasters (3.8 gives the four and the band, no constants)
_SCHEMA["records"] = "records"  # Task 15: the records' native window and similarity floor (4.3, 5.1)
_SCHEMA["v9_series"] = "table"  # Task 4: constants of the 3.3 additions (drivers, families, calendar, sub-hourly)
_SCHEMA["v9_text"] = "table"  # Task 9: constants of the 3.6 text archetypes A and C (3.6 gives shares, not these)
_SCHEMA["panel_key"] = "table"  # Task 12: per-key gains of the other keys on the shared drivers and text (3.7 gives none)
_SCHEMA["bases"] = "table"  # Task 7: base forecasters' constants (3.4 gives classes, shares and regimes, not these)
_SCHEMA["bands"] = "table"  # Task 8: band constants (3.5 gives the kinds, shares and the own factor, not these)
_SCHEMA["real"] = "table"  # Task 21: real-series worlds (3.8 gives no split of the level variant or smoothing kinds)


_SHARES = {
    "top", "step", "panel", "drivers_n", "driver_response", "series_family", "base1_class", "base_regime_learner",
    "base_regime_other", "base_count", "base_relation", "lead_set", "panel_kind", "band", "archetype_mean", "link",
    "know_AC", "know_B", "real_events", "foresight_variant", "base_info_calendar", "base_window", "driver_cycle",
    "driver_spells", "driver_by_class", "driver_fast", "base_late_start", "alert_effect", "content_smooth",
    "text_present", "panel_target_lag", "informed_issue", "long_world",
    "count_kind",  # Task 4: the count family's observation model (3.3 names three, gives no split)
}
# Spec gaps filled by a neutral or controller-ruled default: shock_unannounced (3.6 row C gives no share),
# foresight_variant (3.8 gives no split), lead_set and link (no weights).

def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _check_param(key, v, kind):
    def bad(why):
        raise ValueError(f"params.{key}: {why} (got {v!r})")

    if kind == "prob":
        if not _num(v) or not 0 <= v <= 1:
            bad("must be a probability in [0, 1]")
    elif kind == "probs":
        if not isinstance(v, dict) or not v or not all(_num(x) and 0 <= x <= 1 for x in v.values()):
            bad("must be a non-empty dict of probabilities in [0, 1]")
    elif kind == "ints":
        if not isinstance(v, dict) or not v or not all(_int(x) and x > 0 for x in v.values()):
            bad("must be a non-empty dict of positive ints")
    elif kind == "pint":
        if not _int(v) or v <= 0:
            bad("must be a positive int")
    elif kind in ("problist", "problist3"):
        if not isinstance(v, list) or not v or (kind == "problist3" and len(v) != 3) or not all(_num(x) and 0 <= x <= 1 for x in v):
            bad("must be a non-empty list of probabilities")
    elif kind in ("range", "prange", "irange"):
        if not (isinstance(v, list) and len(v) == 2 and all(_num(x) for x in v)):
            bad("must be a [lo, hi] pair of numbers")
        if not v[0] <= v[1]:
            bad("empty range, lo > hi")
        if kind == "prange" and not (0 <= v[0] and v[1] <= 1):
            bad("range must lie in [0, 1]")
        if kind == "irange" and not (_int(v[0]) and _int(v[1]) and v[0] >= 0):
            bad("must be non-negative ints")
        if kind == "range" and v[0] < 0:
            bad("must be non-negative")
    elif kind == "derived_bg":
        ok = isinstance(v, dict) and set(v) == {"settings", "min_sources", "min_outcomes"}
        ok = ok and _int(v["min_sources"]) and v["min_sources"] >= 2 and _int(v["min_outcomes"]) and v["min_outcomes"] >= 1
        ok = ok and isinstance(v["settings"], list) and len(v["settings"]) == 2
        if ok:
            for s in v["settings"]:
                ok = ok and isinstance(s, dict) and set(s) == {"halflife_rows", "shrinkage"}
                ok = ok and _num(s["halflife_rows"]) and s["halflife_rows"] > 0
                ok = ok and _num(s["shrinkage"]) and 0 <= s["shrinkage"] <= 1
        if not ok:
            bad("needs two settings of halflife_rows > 0 and shrinkage in [0, 1], plus min_sources >= 2 and min_outcomes >= 1")
    elif kind == "parts":
        ok = isinstance(v, dict) and set(v) == {"n_range", "dirichlet_alpha"}
        ok = ok and isinstance(v["n_range"], list) and len(v["n_range"]) == 2 and all(_int(x) for x in v["n_range"])
        ok = ok and 1 <= v["n_range"][0] <= v["n_range"][1] and _num(v["dirichlet_alpha"]) and v["dirichlet_alpha"] > 0
        if not ok:
            bad("needs n_range [lo, hi] ints with 1 <= lo <= hi and dirichlet_alpha > 0")
    elif kind == "stage_rows":
        ok = isinstance(v, dict) and set(v) == {"hourly", "daily"}
        for cls in ("hourly", "daily"):
            t = v.get(cls) if ok else None
            ok = ok and isinstance(t, dict) and set(t) == {"short", "long"}
            for r in (t.values() if ok else ()):
                ok = ok and isinstance(r, list) and len(r) == 2 and all(_int(x) for x in r) and 1 <= r[0] <= r[1]
        if not ok:
            bad("needs hourly and daily, each with short and long [lo, hi] row ranges, 1 <= lo <= hi")
    elif kind == "table":
        if not isinstance(v, dict) or not v:
            bad("must be a non-empty table")
        for k, x in v.items():
            xs = x if isinstance(x, list) else [x]
            if not xs or not all(_num(e) for e in xs):
                bad(f"{k} must be a number or a non-empty list of numbers")
            if k.startswith("p_") and not all(0 <= e <= 1 for e in xs):
                bad(f"{k} must be probabilities in [0, 1]")
            if isinstance(x, list) and not k.startswith("p_") and not k.endswith(("_df", "_choices")) \
                    and not k.startswith("seas_periods_"):  # a *_choices list is a set drawn from, checked by its table
                if len(x) != 2 or x[0] > x[1]:
                    bad(f"{k} must be a [lo, hi] range")
                if k.endswith("_logu") and x[0] <= 0:
                    bad(f"{k} must be positive")
        if key == "bases":
            _check_bases(v, bad)
        if key == "bands":
            _check_bands(v, bad)
        if key == "real":
            _check_real(v, bad)
        if key == "v9_text":
            _check_text_b(v, bad)
            _check_text_ac(v, bad)
            _check_text_def(v, bad)
    elif kind == "bank":
        _check_bank(v, bad)
    elif kind == "records":
        ok = isinstance(v, dict) and set(v) == {"window_rows", "similarity_floor"}
        ok = ok and _int(v["window_rows"]) and v["window_rows"] >= 1
        ok = ok and _num(v["similarity_floor"]) and 0 <= v["similarity_floor"] < 1
        if not ok:
            bad("needs window_rows (a positive int) and similarity_floor in [0, 1)")
    else:  # pragma: no cover
        raise AssertionError(kind)


_BANK_INTS = ("base_count_cap", "window_long_periods", "min_history_rows", "min_band_errors", "phase_mean_periods",
              "alpha_grid", "qlgbm_trees", "qlgbm_leaves", "qlgbm_min_leaf", "qlgbm_train_cap", "qlgbm_min_train_rows")
_BANK_FRACS = ("holdout_frac", "qlgbm_learning_rate", "qlgbm_feature_fraction", "qlgbm_bagging_fraction",
               "qlgbm_scale_floor")


def _check_bank(v, bad):
    """Task 20's base bank: quantiles (three increasing, the middle 0.5), positive ints, fractions in (0, 1],
    alpha_range inside (0, 1], theta_acf_z > 0; base_count_cap at most 4 (the bank has four forecasters)."""
    keys = set(_BANK_INTS) | set(_BANK_FRACS) | {"quantiles", "alpha_range", "theta_acf_z", "qlgbm_clip"}
    if not isinstance(v, dict) or set(v) != keys:
        bad(f"needs exactly the keys {sorted(keys)}")
    q = v["quantiles"]
    if not (isinstance(q, list) and len(q) == 3 and all(_num(x) and 0 < x < 1 for x in q) and q[0] < q[1] < q[2]
            and q[1] == 0.5):
        bad("quantiles must be three increasing probabilities in (0, 1) with 0.5 in the middle")
    for k in _BANK_INTS:
        if not _int(v[k]) or v[k] < 1:
            bad(f"{k} must be a positive int")
    if v["base_count_cap"] > 4 or v["alpha_grid"] < 2 or v["qlgbm_leaves"] < 2:
        bad("base_count_cap must be at most 4, alpha_grid and qlgbm_leaves at least 2")
    if v["qlgbm_min_train_rows"] > v["qlgbm_train_cap"]:
        bad("qlgbm_min_train_rows exceeds qlgbm_train_cap")
    for k in _BANK_FRACS:
        if not _num(v[k]) or not 0 < v[k] <= 1:
            bad(f"{k} must be in (0, 1]")
    a = v["alpha_range"]
    if not (isinstance(a, list) and len(a) == 2 and all(_num(x) for x in a) and 0 < a[0] < a[1] <= 1):
        bad("alpha_range must be [lo, hi] with 0 < lo < hi <= 1")
    if not _num(v["theta_acf_z"]) or v["theta_acf_z"] <= 0:
        bad("theta_acf_z must be positive")
    if not _num(v["qlgbm_clip"]) or v["qlgbm_clip"] <= 0:
        bad("qlgbm_clip must be positive")


_TEXT_B = ("alert_sees_share", "alert_err_sd", "alert_region_sd", "alert_noise_halflife_hours_logu", "alert_law_draws",
           "alert_tier_content_shift", "alert_size_alt_sd", "alert_merge_hours_logu", "alert_subregions_geom_p",
           "alert_tiers_geom_p")


_TEXT_AC = ("shock_gap_days_logu", "p_shock_xi_sd_low", "shock_xi_sd_low", "shock_xi_sd_high", "a_xi_sd",
            "a_xi_floor", "p_shape", "shape_threshold_q", "shape_sigmoid_k", "shape_sigmoid_c_sd", "shape_cap",
            "post_offsets_n", "p_kind_sign_positive", "release_minute_grid", "unannounced_gap_dur_frac",
            "duration_unreliable_max_frac", "loc_cap", "lsc_cap", "lsc_mag_cap", "p_effect_propagates",
            "p_amp_family", "amp_horizon_days_logu")


def _check_text_ac(v, bad):
    """Task 9's archetype A and C constants in v9_text: all present; the five shape shares and six amplitude-family
    shares (v6's) sum to 1; caps positive; the release minute grid divides an hour."""
    miss = [k for k in _TEXT_AC if k not in v]
    if miss:
        bad(f"missing archetype A / C keys {miss}")
    for k, n in (("p_shape", 5), ("p_amp_family", 6)):
        if len(v[k]) != n or abs(sum(v[k]) - 1) > 1e-9:
            bad(f"{k} must be {n} shares summing to 1")
    if not all(_num(v[k]) and v[k] > 0 for k in ("shape_cap", "loc_cap", "lsc_cap", "lsc_mag_cap", "a_xi_floor")):
        bad("caps and the A intensity floor must be positive")
    if not _int(v["release_minute_grid"]) or v["release_minute_grid"] < 1 or 60 % v["release_minute_grid"]:
        bad("release_minute_grid must be a whole number of minutes dividing 60")


def _check_text_b(v, bad):
    """Task 10's archetype B constants in v9_text: all present; shares in [0, 1]; sds non-negative; the law's
    Monte Carlo draws a whole number of at least 100; the tier and sub-region laws' geometric weights in [0, 1)."""
    miss = [k for k in _TEXT_B if k not in v]
    if miss:
        bad(f"missing archetype B keys {miss}")
    if not all(0 <= x <= 1 for x in v["alert_sees_share"]):
        bad("alert_sees_share must be a [lo, hi] range in [0, 1]")
    if not all(_num(v[k]) and v[k] >= 0 for k in ("alert_tier_content_shift", "alert_size_alt_sd")) or \
            not all(x >= 0 for k in ("alert_err_sd", "alert_region_sd") for x in v[k]):
        bad("archetype B sds and the tier content shift must be non-negative")
    if not _int(v["alert_law_draws"]) or v["alert_law_draws"] < 100:
        bad("alert_law_draws must be a whole number, at least 100")
    if not all(_num(v[k]) and 0 <= v[k] < 1 for k in ("alert_subregions_geom_p", "alert_tiers_geom_p")):
        bad("alert_subregions_geom_p and alert_tiers_geom_p must be numbers in [0, 1) (0: the uniform law)")


_TEXT_DEF = ("p_report_shock", "report_quantile", "report_window_periods", "report_min_rows", "report_prob",
             "report_delay_hours_logu", "chatter_touched_min", "chatter_branching", "chatter_decay_hours_logu",
             "chatter_change_gain", "chatter_change_cap", "chatter_hour_amp", "chatter_scale_halflife_rows_logu",
             "chatter_max_per_row", "p_hidden_shock", "unrelated_gap_hours_logu", "unrelated_span_hours_logu",
             "reactive_size_alt_sd", "misdate_rows", "spurious_b_run_updates",
             "spurious_b_per_update", "spurious_max_per_row", "unrelated_length_sd", "content_centre_pseudo_kinds",
             "content_centre_pseudo_choices", "p_content_centre_stream", "p_release_consensus",
             "release_consensus_agree", "p_reliability_direction_real", "reliability_direction_real")


def _check_text_def(v, bad):
    """Task 11's archetype D, E and F and extraction-error constants in v9_text: all present; quantiles and
    probabilities in [0, 1] (the report quantile inside (0, 1)); the chatter branching ratio below 1 and its hour
    amplitude at most 1, so rates stay positive and finite; whole numbers where they count rows or statements."""
    miss = [k for k in _TEXT_DEF if k not in v]
    if miss:
        bad(f"missing archetype D / E / F keys {miss}")
    if not (0 < v["report_quantile"][0] and v["report_quantile"][1] < 1) or not all(0 <= x <= 1 for x in v["report_prob"]):
        bad("report_quantile must lie inside (0, 1) and report_prob in [0, 1]")
    if not (_num(v["chatter_touched_min"]) and 0 < v["chatter_touched_min"] < 1):
        bad("chatter_touched_min must lie in (0, 1)")
    if not (0 <= v["chatter_branching"][0] and v["chatter_branching"][1] < 1):
        bad("chatter_branching must be a [lo, hi] range in [0, 1)")
    if not (0 <= v["chatter_hour_amp"][0] and v["chatter_hour_amp"][1] <= 1) or v["chatter_change_gain"][0] < 0:
        bad("chatter_hour_amp must lie in [0, 1] and chatter_change_gain be non-negative")
    if not all(_num(v[k]) and v[k] > 0 for k in ("chatter_change_cap", "spurious_b_per_update")) or \
            not all(_num(v[k]) and v[k] >= 0 for k in ("reactive_size_alt_sd", "unrelated_length_sd")):
        bad("chatter_change_cap and spurious_b_per_update must be positive, the size and length sds non-negative")
    if not all(_int(v[k]) and v[k] >= lo for k, lo in (("report_min_rows", 2), ("chatter_max_per_row", 1),
                                                        ("spurious_max_per_row", 1))):
        bad("report_min_rows (at least 2), chatter_max_per_row and spurious_max_per_row (at least 1) must be whole "
            "numbers")
    if not (_num(v["spurious_b_run_updates"]) and v["spurious_b_run_updates"] > 0):
        bad("spurious_b_run_updates must be positive")
    if not (_num(v["content_centre_pseudo_kinds"]) and v["content_centre_pseudo_kinds"] > 0):
        bad("content_centre_pseudo_kinds must be positive (at 0 a one-kind world's centre would vanish)")
    elif not (isinstance(v["content_centre_pseudo_choices"], list) and v["content_centre_pseudo_choices"]
              and all(_num(x) and 0 <= x <= v["content_centre_pseudo_kinds"] for x in v["content_centre_pseudo_choices"])):
        bad("content_centre_pseudo_choices (gate C: the per-world pseudo-kind draw) must be a non-empty list of "
            "numbers in [0, content_centre_pseudo_kinds]")
    if not (_num(v["p_content_centre_stream"]) and 0 <= v["p_content_centre_stream"] <= 1):
        bad("p_content_centre_stream (gate C: the share of worlds centred stream by stream) must be in [0, 1]")
    if not all(_num(v[k]) and 0 <= v[k] <= 1 for k in ("p_release_consensus", "release_consensus_agree",
                                                       "p_reliability_direction_real")):
        bad("p_release_consensus, release_consensus_agree and p_reliability_direction_real (gate B text fix: the "
            "consensus share and agreement, Task 33; the share of worlds with real extraction reliability) must be "
            "in [0, 1]")
    rr = v["reliability_direction_real"]
    if not (isinstance(rr, list) and len(rr) == 2 and all(_num(x) for x in rr) and 0 <= rr[0] <= rr[1] <= 1):
        bad("reliability_direction_real (gate B text fix: direction reliability of real extraction, Task 34) must be "
            "a [lo, hi] range inside [0, 1]")
    if not all(_int(x) and x >= 1 for x in v["misdate_rows"]) or v["report_window_periods"][0] <= 0:
        bad("misdate_rows must be whole rows, at least 1 (misdating moves a statement later, never earlier), and "
            "report_window_periods positive")


_BASES = ("block_issue_hour", "informed_bias_sd", "informed_err_sd", "informed_err_phi", "informed_issue_share",
          "p_oracle", "oracle_w", "oracle_eta_logu", "mix_w", "mix_phi", "mix_eta_logu", "p_naive_one_row",
          "drift_scale_logu", "collapse_row", "collapse_factor", "collapse_phi", "collapse_bias_logu", "frozen_row",
          "late_start_frac", "p_outage", "outage_count", "outage_hours_logu", "copy_noise", "p_copy_input",
          "weak_noise_factor", "weak_err_phi", "scale_halflife_rows", "p_info_lead", "pw_flag_min_rows_logu",
          "p_driver_fewer", "driver_older_frac_short_period", "analogue_k", "analogue_periods", "analogue_window_rows",
          "p_fewer_keep", "p_info_part", "roll_short_rows", "first_fit_long_periods", "copy_input_wait_long_periods",
          "doy_min_days", "history_ets_grid", "history_refits_per_day")
_BASES_OPT = ("p_weak_moderate", "weak_moderate_factor")
_BASES_UNIT = ("informed_err_phi", "informed_issue_share", "oracle_w", "mix_w", "mix_phi", "collapse_row",
               "collapse_phi", "frozen_row", "late_start_frac", "weak_err_phi", "driver_older_frac_short_period")
_BASES_INT = ("outage_count", "analogue_k", "analogue_periods", "analogue_window_rows", "scale_halflife_rows",
              "roll_short_rows", "first_fit_long_periods", "copy_input_wait_long_periods", "doy_min_days",
              "history_ets_grid", "history_refits_per_day")


def _check_bases(v, bad):
    miss = set(_BASES) - set(v)
    extra = set(v) - set(_BASES) - set(_BASES_OPT)
    if miss or extra:
        bad(f"bases keys mismatch (missing={sorted(miss)}, unknown={sorted(extra)})")
    if not all(0 <= x <= 1 for k in _BASES_UNIT for x in (v[k] if isinstance(v[k], list) else [v[k]])):
        bad("the bases' shares, autocorrelations and row fractions must lie in [0, 1]")
    if not all(_int(x) and x >= 1 for k in _BASES_INT for x in (v[k] if isinstance(v[k], list) else [v[k]])):
        bad("the bases' counts and row lengths must be whole numbers, at least 1")
    h = v["block_issue_hour"]
    if not (isinstance(h, list) and 0 <= h[0] and h[1] <= 24):
        bad("block_issue_hour is a range of hours in [0, 24]")
    if v["collapse_factor"][0] < 1 or v["weak_noise_factor"][0] < 0:
        bad("collapse_factor is at least 1 and weak_noise_factor non-negative")
    if "weak_moderate_factor" in v and v["weak_moderate_factor"][0] < 0:
        bad("weak_moderate_factor must be non-negative")


_BANDS = ("trail_window_rows", "trail_min_errors", "cond_min_rows", "cond_fit_rows_max",
          "cond_recent_halflife_short_periods", "cond_ridge_lambda", "cond_delta_frac_mean_abs", "own_factor_log_sd",
          "own_factor_halflife_short_periods")


def _check_bands(v, bad):
    if set(v) != set(_BANDS):
        bad(f"bands needs exactly the keys {sorted(_BANDS)}")
    w = v["trail_window_rows"]
    if not (isinstance(w, list) and len(w) == 2 and all(_int(x) for x in w) and 1 <= w[0] <= w[1]):
        bad("bands.trail_window_rows is a range of whole rows, at least 1")
    if not all(_int(v[k]) and v[k] >= 2 for k in ("trail_min_errors", "cond_min_rows", "cond_fit_rows_max")):
        bad("the bands' minimum counts and row caps are whole numbers, at least 2")
    if v["cond_fit_rows_max"] < v["cond_min_rows"]:
        bad("bands.cond_fit_rows_max must be at least cond_min_rows")
    if not (_num(v["cond_recent_halflife_short_periods"]) and v["cond_recent_halflife_short_periods"] > 0):
        bad("bands.cond_recent_halflife_short_periods must be positive")
    if not (_num(v["cond_ridge_lambda"]) and v["cond_ridge_lambda"] >= 0):
        bad("bands.cond_ridge_lambda must be non-negative")
    if not (_num(v["cond_delta_frac_mean_abs"]) and v["cond_delta_frac_mean_abs"] > 0):
        bad("bands.cond_delta_frac_mean_abs must be positive")
    for k in ("own_factor_log_sd", "own_factor_halflife_short_periods"):
        r = v[k]
        if not (isinstance(r, list) and len(r) == 2 and all(_num(x) for x in r) and 0 < r[0] <= r[1]):
            bad(f"bands.{k} is a positive range lo <= hi")


_REAL = ("p_level_learner", "p_smooth_snaive", "p_smooth_phase_mean", "opfc_issue_hour", "std_min_rows",
         "foresight_min_signal_share", "foresight_redraws")


def _check_real(v, bad):
    if set(v) != set(_REAL):
        bad(f"real needs exactly the keys {sorted(_REAL)}")
    if v["p_smooth_snaive"] + v["p_smooth_phase_mean"] > 1 + 1e-9:
        bad("p_smooth_snaive + p_smooth_phase_mean must be at most 1 (exponential smoothing takes the rest)")
    if not (_num(v["opfc_issue_hour"]) and 0 <= v["opfc_issue_hour"] < 24):
        bad("opfc_issue_hour is an hour in [0, 24)")
    if not all(_int(v[k]) and v[k] >= lo for k, lo in (("std_min_rows", 2), ("foresight_redraws", 0))):
        bad("std_min_rows (at least 2) and foresight_redraws are whole numbers")
    if not (_num(v["foresight_min_signal_share"]) and 0 <= v["foresight_min_signal_share"] <= 1):
        bad("foresight_min_signal_share is a share in [0, 1]")


def validate(m):
    if not isinstance(m, dict) or set(m) != {"shares", "params"}:
        raise ValueError("manifest must have exactly 'shares' and 'params'")
    got = set(m["shares"]) if isinstance(m["shares"], dict) else set()
    for key in sorted(_SHARES - got):
        raise ValueError(f"shares.{key}: missing")
    for key in sorted(got - _SHARES):
        raise ValueError(f"shares.{key}: unknown key")
    for key, table in m["shares"].items():
        if not isinstance(table, dict) or not table:
            raise ValueError(f"shares.{key}: must be a non-empty table")
        if not all(_num(w) and w >= 0 for w in table.values()):
            raise ValueError(f"shares.{key}: weights must be non-negative numbers")
        s = sum(table.values())
        if abs(s - 1) > 1e-9:
            raise ValueError(f"shares.{key}: weights sum to {s!r}, not 1")
    for key, v in m["params"].items():
        if key not in _SCHEMA:
            raise ValueError(f"params.{key}: unknown key")
        _check_param(key, v, _SCHEMA[key])
    for key in _SCHEMA:
        if key not in m["params"]:
            raise ValueError(f"params.{key}: missing")
    return m


def default_path():
    env = os.environ.get("EVENTPFN9_MANIFEST", "").strip()
    if env:
        p = Path(env)
        if not p.is_absolute() and not p.exists():
            cand = Path(__file__).resolve().parents[2] / p
            if cand.exists():
                return cand
        return p
    return DEFAULT_PATH


def load(path=None):
    p = Path(path) if path else default_path()
    if not p.is_absolute() and not p.exists():
        cand = Path(__file__).resolve().parents[2] / p
        if cand.exists():
            p = cand
    with open(p) as f:
        return validate(json.load(f))


def _norm(x):
    if isinstance(x, dict):
        return {k: _norm(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_norm(v) for v in x]
    if isinstance(x, float) and x.is_integer():
        return int(x)
    return x


def digest(m):
    blob = json.dumps(_norm(m), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def choice(rng, m, key):
    """Draw a label from the share table `key`; a weight of 0 is never drawn."""
    table = m["shares"][key]
    labels = list(table)
    w = np.array([table[k] for k in labels], dtype=float)
    return labels[int(rng.choice(len(labels), p=w / w.sum()))]


_STEP_NAMES = ("1m", "5m", "15m", "30m", "1h", "1d")  # steps.STEPS names, the canonical ones


def step_class(step):
    """Spec section 6 classes: '1h' hourly, '1d' daily, '1m' / '5m' / '15m' / '30m' subhourly."""
    if step not in _STEP_NAMES:
        raise KeyError(f"unknown step {step!r}")
    return {"1h": "hourly", "1d": "daily"}.get(step, "subhourly")
