---
version: 1
slug: "live-drone-monitor"
primary_target: "live/index.html"
related_targets: ["live/styles.css", "live/app.js"]
---

Scope: Brand surface; V5.1 local acoustic monitor. Product lane: premium web presence for content creators and local businesses — Designs of Desire studio. Preserve the established layout and responsive behavior for this model integration.
Audience: the owner starts the Windows launcher, permits local microphone access, and inspects the active CNN V5.1 BASIC C0/A0 candidate's raw logits and provisional drone/no-drone label.
Evidence: checkpoint `17244edf2b78457307d9501088b2a09d256a81070566a307fbb23b69459107c5`; run `cnn-v51-006-c0-s42`; 23,585 parameters; provisional client-side threshold −0.1326289773 selected by clip-level validation F1. Validation was reused for model/checkpoint selection and does not establish live false-alarm performance. Test/OOD data remain locked.
Behavior: show one of two provisional client-side labels: “Drone detected” after a two-of-three vote over raw logits at −0.1326289773, otherwise “No drone detected.” Speak the active label once when it changes; default to spoken labels on, with a visible mute control. Quiet input is not scored and cannot cast a vote; make that limitation visible beside the no-drone label. Do not describe logits as probabilities or present the label as validated. Recording remains explicit and local; keep the candidate checkpoint under project `local/`, outside Git.
Anti-references: cream/heavy serif/terracotta; near-black/single neon; centered gradient blob/pills; Inter/Poppins/Roboto for both display/body; repeated three-card grids; decorative 01/02/03; stock images; star-rating carousels; four-column one-page footers.

## Direction contract

THESIS: A personal portfolio instrument that makes live sound and the current detection legible at a glance; the previous dark editorial landing treatment gives way to the owner's supplied monitor screenshot.
OWN-WORLD: Cool blue-grey surfaces, dark slate text, clear blue waveform and action accents, a restrained rust drone state, fine square rules, and measured technical labels.
STORY: The visitor sees microphone state, live input and the provisional result, then starts or stops listening. Model identity and validation limits stay available below the instrument.
FIRST VIEWPORT: Personal name and website link in a compact header; one large “Drone sound monitor” heading; a full-width bordered instrument with a 65/35 signal/result split; microphone controls and local-audio note along its base.
FORM: Owner-supplied screenshot reference; seed: none (pinned), pinned by the attached “drone-detector-drone-detected.png” monitor screenshot.
FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance

## Finish review · 2026-11-29

Verdict: visual and responsive review passed. Chrome DevTools MCP captures are stored outside Git at `local/study-v5-1/screenshots/v51-monitor-desktop.png` (1890 × 900) and `v51-monitor-mobile.png` (390 px wide). The mobile document and body widths both equal the viewport; the browser console is clear. The mechanical detector returned no findings. The local health check reports the selected V5.1 BASIC checkpoint and provisional threshold. The bundled Impeccable CLI 4.12.0 still rejects `audit` as an unknown command, so its formal audit report could not be generated.
