# FaceShield

**Unified Defense Against Facial Side-Channel Leakage in Video Calls**

A single webcam on a video call leaks two things at once:

1. **Reflection leak** — light bouncing off a person's skin reveals which app they're
   using on screen (reproducing the attack style of FaceTell, USENIX Security 2026).
2. **Lip leak** — mouth motion reveals what they're saying, even muted (reproducing
   standard visual-speech / lip-reading inference).

Both have been demonstrated *separately* in the literature. Nobody has built one
defense that protects both, on the same face, in the same call, without making the
video look obviously filtered. That's what this project builds and evaluates.

## Phased scope

| Phase | Status | Contents |
|---|---|---|
| **Core (required)** | this repo | reflection baseline, lip-reading baseline, joint defense filter, accuracy-drop + naturalness evaluation |
| **Stretch (optional)** | scaffolded, not built | eye / eyeglass reflection as a third leak channel |

## Repo layout

```
faceshield/
├── data_collection/   # consent protocol + recording script (run on your own laptop)
├── data/
│   ├── raw/           # recorded sessions land here (gitignored)
│   └── processed/     # extracted ROI time-series / frames (gitignored)
├── baselines/
│   ├── reflection/    # skin-ROI extraction + app-ID classifier
│   └── lipreading/    # mouth-ROI extraction + GRID-corpus prep + slot classifier
├── defense/           # joint filter: photometric stabilizer + mouth motion smoother
├── eval/              # re-runs both attackers against defended video, scores drop
└── docs/
    ├── protocol.md     # data collection protocol (consent, sessions, labeling)
    └── references.md   # literature this project builds on
```

## Status

This is the **scaffold** — folder structure, data collection tooling, baseline
pipelines with working feature-extraction code, and model skeletons with the
architecture decided but weights untrained (no real data run through it yet).
The code runs end-to-end on dummy/synthetic input to confirm shapes and
wiring; it is not yet trained on real data. Lip-reading's baseline is scoped
for the public GRID corpus (closed-set, per grammar slot); reflection still
needs real recorded video (self-recorded, or FaceTell's released artifact —
see `docs/references.md`).

**Next action for you:**
- Lip-reading now trains on the public GRID corpus instead of self-recorded
  clips — download it (see `docs/references.md`) and run
  `baselines/lipreading/prepare_grid.py` to convert a speaker's videos into
  training features.
- Reflection still needs real recorded video: read `docs/protocol.md`, then
  run `data_collection/record_session.py` on your own laptop (it needs a
  webcam — this cloud workspace doesn't have one) — unless the FaceTell
  artifact (also in `docs/references.md`) turns out to cover this too.

## Ethics & scope (non-negotiable)

- Own devices, own face, own speech, or explicitly consenting volunteers only.
- No real passwords, PINs, or sensitive content typed/spoken during recording.
- No covert recording of anyone who hasn't agreed to be in the dataset.
- This repo only ever processes video **you** have consent to use.
