# SPDX-License-Identifier: GPL-3.0-or-later
"""Adaptive teacher-ratio policy. Deliberately independent of model and I/O."""

def validated_promotion(report):
    return (report.get("promote") is True
            and report.get("full_gate_run") is not False
            and report.get("decision")!="screen_reject"
            and report.get("pairs",0)>=20
            and report.get("capped",1)==0
            and report.get("paired_lower_95",0)>.5)

def advance(ratio, stalls, generation, report, start=.85, target_gen=100,
            min_ratio=0., max_ratio=.90, max_drop=.02, stall_patience=3,
            recovery_step=.03):
    """Linear nominal schedule, only decreased after an accepted full gate.

    Repeated unsuccessful gates trigger a conservative recovery experiment;
    they are not interpreted as statistically established regressions.
    """
    nominal=max(min_ratio,start*(1-generation/target_gen))
    if validated_promotion(report):
        return round(max(min_ratio,min(ratio,max(nominal,ratio-max_drop))),6),0,"validated_promotion"
    stalls+=1
    if stalls>=stall_patience:
        return round(min(max_ratio,ratio+recovery_step),6),0,"recovery_after_stall"
    return ratio,stalls,"hold_after_unconfirmed_candidate"
