# Response policy and BEAKER application

BEAKER identifies gaps in spatial action grounding, temporal/procedural
integration, matching explanations to the evidence's granularity, and laboratory
execution knowledge. Expert procedural captions improved some video-task results.
Its evaluation is offline and single-turn; it does not validate interactive error
recovery or establish real-robot execution success. These findings motivate our
design; the rules below are our engineering choices, not BEAKER recommendations
or a reproduced benchmark result.

Source: [BEAKER, sections 4.6, 5 and 6](https://arxiv.org/html/2611.06911v1).

## Implemented policy

`response_policy.py` produces structured recommendations with:

- Exact target where supported: rack/column/rows, source, deck slots or recorded
  command destination. Unknown target fields stay unknown.
- Observation separately from diagnosis: empty rack holes do not establish that
  the corresponding tips are currently absent from the pipette.
- Execution context: in-flight command, last completed command, possible affected
  destinations and uncertainty after interrupted/failed liquid handling.
- Immediate host hold request, operator correction, verification requirements,
  and explicit prohibitions against blind retry/skip or automatic resume.
- Evidence-specific rationale. A successful software command is not relabeled a
  measured successful transfer, and an uncertain aspiration is not automatically
  described as a damaged plate.

Our structured command context serves as an evidence-based procedural summary.
It is not an expert annotation, and no LLM caption is treated as independent
confirmation of the image from which it was generated. No LLM, new model weights,
or autonomous motion planner is added.

## Recommendations by state

| Evidence and execution state | Immediate action | Correction and fresh verification |
|---|---|---|
| Selected rack holes empty; no liquid handling started | pause | Host confirms hold; operator chooses a verified unused complete set; inspect all eight attached tips before aspiration. |
| Missing tips after aspiration started | call_human | Hold downstream transfer; reconcile liquid in tips and affected operations. No assertion that the plate is already damaged. |
| Missing tips after dispense/mix began | call_human | Review potentially affected destinations and propagation; decide whether to restart or replace affected material. |
| Calibrated source insufficiency before aspiration | pause | Replenish identified source with approved reagent; fresh usable-volume measurement and identity check. |
| Source insufficiency detected after handling began | call_human | Reconcile preceding aspiration and dispenses before replenishment/restart; replenishment alone does not repair transfers. |
| Swapped plates before liquid handling | pause | Operator corrects placement after confirmed stop; verify identity, pose and restart point. |
| Swapped plates after liquid handling | call_human | Determine where liquid was delivered and any labware contact before rearrangement. |
| Confirmed unexpected starting-well liquid | pause before handling; call_human afterward | Investigate/replace plate, verify its preparation and affected wells; do not assume liquid identity. |
| Proposed command disagrees with protocol | pause before handling; call_human if state already uncertain | Resolve the expected-versus-proposed well/volume/order discrepancy; do not dispatch until host approves. |
| Duplicate, interrupted or timed-out command | call_human | Establish actual completion and physical state before deciding a restart point. |
| Unobservable, stale or wrong-run evidence | review recommendation, no physical-fault diagnosis | Obtain fresh, correctly associated evidence or documented operator verification before the affected operation. |

`pause` and `call_human` are recommendation labels. Both require the host to
control the robot; neither immediately stops an in-flight motion. Review requests
are separate from physical fault alarms and do not count as confirmed faults.

Retry and skip remain ineligible automatically. A future recovery implementation
must establish that the cause has been corrected and that repeating an operation
cannot double-dose or contaminate material, or that skipping is explicitly allowed
by the approved protocol. Host approval and independent re-verification are still
required. The current adapter has no automatic hold-release or recovery lifecycle.

## Tests and remaining validation

Project-authored tests exercise pre/post-aspiration responses, potential destination
impact, missing metadata, event freshness, contradictory sequence/completion,
timeout, independent measurement scope and no blind retry/automatic resume.
These are engineering regression tests, not an expert-curated BEAKER evaluation.

Before live use, have a workshop host/lab technician review representative
recommendations and replay corrections that succeed, fail or leave state unknown.
Measure inappropriate retry/skip/resume rates, unnecessary escalation and correct
identification of affected wells, separately from fault-detection accuracy.
