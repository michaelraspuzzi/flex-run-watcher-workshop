"""Deterministic recovery recommendations inspired by BEAKER's diagnostic gaps.

These are project policies, not recovery rules validated by BEAKER. Never execute
robot motions or automatically release a hold from this module.
"""


def recommend(fault, check, evidence, context, detail=""):
    phase = context["phase"]
    uncertain = context.get("execution_uncertain", False)
    action = "pause" if phase in ("preflight", "pickup") and not uncertain else "call_human"
    target = evidence.get("target") or evidence.get("source") or detail or "unresolved location"
    verify = []
    correction = "Inspect the evidence and reconcile the physical state with the approved protocol."
    forbidden = ["Do not skip a required transfer.", "Do not repeat an uncertain dispense.",
                 "Do not resume solely because an alarm disappeared."]
    if fault in ("tip_miss", "missing_tips"):
        if check == "selected_tips":
            target = {"rack": context.get("tip_rack"), "column": context.get("tip_column"),
                      "empty_rows": evidence.get("empty_rows", [])}
            observation = "Selected rack positions appear empty; attachment has not been established by this image."
        else:
            observation = "Tip pickup/attachment evidence indicates a problem; inspect the reported channels."
        correction = "Have the operator select a verified unused complete tip set and correct attachment using the approved recovery procedure."
        verify = ["All eight intended tips independently verified attached", "Fresh source and destination checks", "Host confirms restart point"]
        if phase not in ("preflight", "pickup"):
            correction = "Hold further transfers. Inspect liquid in tips and identify transfers potentially affected before deciding whether to replace tips or restart affected wells."
    elif fault in ("low_water", "low_dye"):
        target = evidence.get("target") or {"water_2": "D2:A2", "water_3": "D2:A3", "dye": "D2:A1"}.get(evidence.get("source"), target)
        observation = "Calibrated source measurement is insufficient for the stated withdrawal requirement."
        correction = "Have the operator replenish the identified source with the approved reagent."
        verify = ["Fresh calibrated usable-volume measurement including uncertainty and dead volume", "Correct source identity verified", "Host confirms restart point"]
        if phase not in ("preflight", "pickup"):
            correction = "Reconcile the last aspiration and any downstream dispenses before replenishment and restart; topping up cannot repair an uncertain transfer."
    elif fault == "plates_swapped":
        target = ["D1", "D3"]
        observation = "Observed D1/D3 plate appearances conflict with the expected arrangement."
        correction = "Have the operator correct the plate arrangement after the host confirms motion has stopped."
        verify = ["Fresh D1/D3 identity and placement check", "Position check if placement changed", "Host confirms restart point"]
        if phase not in ("preflight", "pickup"):
            correction = "Assess where liquid was actually delivered and whether labware was contacted before moving or replacing plates."
    elif fault == "prefilled_wells":
        target = evidence.get("wells", detail)
        observation = "An external measurement reports unexpected liquid in the identified starting wells."
        correction = "Have the operator investigate or replace the starting plate; do not assume the liquid is water."
        verify = ["Correct plate identity and preparation", "Fresh per-well checks covering affected destinations", "Host confirms restart point"]
    else:
        observation = evidence.get("reason", "Observed execution or physical state differs from the expected state.")
        verify = ["Resolve the named discrepancy using fresh independent evidence", "Reconcile any in-flight command and affected wells", "Host confirms restart point"]
    if uncertain:
        action = "call_human"
    if phase == "aspiration_started":
        consequence = "Liquid in tips may be uncertain. No destination delivery has been logged yet; this does not prove the plate is damaged or undamaged."
    elif phase == "destination_contact_possible":
        consequence = "At least one dispense or mix has begun. Review affected destinations and downstream propagation; commanded volume is not measured volume."
    else:
        consequence = "No liquid-handling command has been observed to start. Confirm the host has actually held the robot."
    return {"action": action, "reason": observation + " " + consequence,
            "target": target, "observation": observation, "context": context,
            "immediate_instruction": "Request a host-controlled hold and confirmation; do not issue ad hoc motion commands.",
            "operator_correction": correction, "resume_requires": verify,
            "forbidden_actions": forbidden, "retry_eligible": False, "skip_eligible": False,
            "host_approval_required": True, "automatic_resume": False,
            "validation": "Project-authored policy; expert review and live recovery validation pending."}
