TOPA HRI V10.1 — latched decision windows (local simulation)

INSTALL
Copy topa_simulation_v10_1.py, decision_window_v10_1.py and
experiment_storage_v10_1.py to the existing delta-robot-mujoco folder.
Keep V10 and all its dependencies, including scenario_environment_v10.py,
scenario_screen_v10.py, authority_policy.py, gemini_agent_v8.py,
topa_monte_carlo.py, topa_detector.py, delta_closed.xml, the trusted trained
detector, and v10_screening/scenario_catalog.json. No new packages or
screening/training are necessary if the V10 catalog already works.
Optional: copy test_decision_window_v10_1.py for the pure unit tests.

RUN
  python topa_simulation_v10_1.py --ai mock
  python topa_simulation_v10_1.py --ai gemini
Use the activated .venv and the existing Gemini API key environment variable.
Use distinct study roots for mock and Gemini data, e.g.:
  python topa_simulation_v10_1.py --ai mock --study-root ~/Desktop/TOPA_HRI_V10_1_Mock
  python topa_simulation_v10_1.py --ai gemini
Default save root: ~/Desktop/TOPA_HRI_V10_1_Pilots
For formal data, once validated and protocol approved, use a different root:
  python topa_simulation_v10_1.py --ai gemini --study-root ~/Desktop/TOPA_HRI_V10_1_Study


LOGGING
New decision_events.csv records episode closing reason/outcome. Summary
and manifest add protocol_version, human_window_s, decision_episodes,
human_continue_decisions, human_pause_decisions, human_manual_decisions,
human_no_response_timeouts, human_no_response_trial_end, ai_unresolved_trial_end.
Original alert evidence remains in operator_events.csv (detector_alert rows)
and AI request snapshot. live_predictions.csv includes episode ID and remaining
human time. All original logs and unique run folders are retained.

VALIDATION
Use S02 in each mode, first with mock then Gemini. Try explicit CONTINUE
in human-only and static, leave one trial unanswered, and confirm human
controls are disabled in AI-only. In dynamic a human decision is only expected
if the policy delegates (mock may request review; Gemini may choose autonomously).
Test severe S06 and a delay exceeding the deadline in dynamic:
  python topa_simulation_v10_1.py --ai mock --mock-delay 5 --decision-deadline 3 --study-root ~/Desktop/TOPA_HRI_V10_1_Mock
Use S02/S04/S06 to inspect actual allocation; not every scenario requires a pause.
Late alerts (especially S03) may not have five seconds left before task end;
these are logged separately. Do not interpret trial-end truncation as a choice.

Author-side checks: Python syntax; four lifecycle unit tests; stubbed full
simulation-loop tests using synthetic brief alerts and fake physics/clock/AI
for all four modes, delayed AI, human timeout, and manual monitoring action.
No actual MuJoCo, Qt or Gemini execution was performed here. Noise, recovery,
model, thresholds, scenario replay and physics code remain from V10.
Do not pool V10 and V10.1 participant runs as the same experimental protocol.
