# Dosimetrist training design review

## Learner test

The original 24-step build was not an effective lesson. It reproduced menu and dialog events at
the same granularity as the source annotations, which made the workflow feel mechanical and left
the learner to infer the planning purpose. The changed-region detector also supplied attention
regions that were not verified cursor locations, so several “Click here” cues were incorrect.

The revised demo uses eight planning tasks. Atomic application actions remain available as ordered
substeps, but the navigation and progress model now follow clinically meaningful outcomes.

| Task | Value to a trainee | Explanation added | Important remaining gap |
|---|---|---|---|
| Create the course and plan record | Establishes where the plan lives before parameters are entered. | Connects course/plan creation to all downstream plan objects. | A complete video should show the prerequisite patient, image, and course checks. |
| Enter and verify the prescription | Teaches deliberate entry and arithmetic verification rather than field completion alone. | Explains that fraction dose and count must match the approved directive. | Show the approved source of truth alongside Eclipse and demonstrate mismatch handling. |
| Assign target and reference point | Makes the plan-to-structure relationship explicit. | Adds a laterality/name check and a visible completion criterion. | Explain the department’s reference-point convention and how to handle multiple candidates. |
| Select machine and orientation | Prevents foundational setup choices from looking like administrative clicks. | Connects both choices to the coordinate and delivery context. | Show how the learner verifies these values against simulation documentation. |
| Create the first static 6X field | Groups technique, energy, dose-rate display, and confirmation into one beam-definition task. | Explains that these choices establish the beam model and delivery mode. | A complete case should explain why the approved technique and energy were selected. |
| Set the first field angle | Treats gantry entry as geometry, not data entry. | Explains its relationship to beam direction and the future opposing field. | Add beam’s-eye-view orientation, patient clearance, and collision-check workflow. |
| Fit the MLC aperture | Provides the strongest teachable visual sequence in the recording. | Explains the role of target selection, margin, automatic fitting, and jaw review. | Add a zoomed BEV comparison and explicit target/OAR aperture review criteria. |
| Create and inspect the opposing field | Closes the recorded workflow with a verification task. | Explains that inherited parameters must still be reviewed. | Continue through calculation, normalization, evaluation, documentation, and approval. |

## Production learning model

Every future task should answer the same questions in the same order:

1. **Goal:** What planning outcome is being created?
2. **Prerequisites:** What approved information or application state must already exist?
3. **Why:** Which downstream planning object or decision depends on this task?
4. **Do:** What is the shortest correct sequence of application actions?
5. **Verify:** What visible state proves the task succeeded?
6. **Coach:** What common mistake, ambiguity, or automatic default requires deliberate review?
7. **Continue:** What becomes possible after the task is complete?

The learner interface should group events into tasks; the audit interface should retain every
atomic event. These are different products built from the same evidence.

## Adaptable instruction policy

- Write the instruction around the approved source of truth: planning directive, simulation record,
  structure set, plan design, or department policy.
- Represent dose, fractions, structures, machine, orientation, technique, energy, geometry, margins,
  and related field choices as case variables rather than fixed instructions.
- Put recorded values in a visually separate **Example shown** block; never present them as defaults.
- State when a task applies. Course creation, opposing fields, MLC fitting, and other branches are
  conditional rather than universal steps.
- Keep verification generic: confirm that the displayed result matches the current approved case.
- Preserve the exact values in the audit/evidence layer so reviewers can still verify the recording.

## Visual guidance policy

- Display a pointer or “Select here” target only when a verified pointer coordinate or reviewed
  hotspot exists.
- Use ordinary video playback when location evidence is unavailable.
- Treat visual-change regions as detection evidence, never as click coordinates.
- Allow several verified hotspots inside one task so the cue can advance with each substep.
- Pair each animation with a static before/after comparison and an accessible text instruction.
- Zoom only after the control location has been verified; preserve enough surrounding UI for the
  trainee to remain oriented.

## Better source recording requirements

The end-to-end demonstration should begin with prerequisite verification and continue through dose
calculation, normalization, plan evaluation, documentation, independent review, and approval. It
should avoid aborted attempts and unrelated application switching, pause briefly after important
state changes, and capture visible pointer telemetry or interaction logs when permitted. The
approved curriculum should remain a separate layer so reviewers can merge, split, reorder, or
explain source actions without modifying the evidence record.
