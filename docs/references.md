# References This Project Builds On

Paraphrased summaries only — no reproduced text from any paper. Read the
originals for exact methodology/numbers.

## Attacks being reproduced as baselines

- **Facial-reflection app identification** — Huang et al., "FaceTell,"
  USENIX Security 2026. Demonstrates that light reflected off a person's
  face/skin during a video call carries enough signal to identify which
  app is active on their screen, with very high reported accuracy across
  dozens of apps. Countermeasures are discussed conceptually in the paper
  but not built or evaluated — that gap is exactly what FaceShield's
  reflection-defense half addresses. The authors released an artifact
  package (source code, pre-trained models, a sample dataset) via Zenodo
  (DOI 10.5281/zenodo.16925324) for reproducibility — worth checking before
  committing to a full self-recorded reflection dataset; its actual size/
  coverage hasn't been inspected yet.

- **Video-based lip-reading / visual speech recognition** — a mature research
  area; closed-set and open-vocabulary lip-reading models have been shown
  to reconstruct speech from mouth motion alone, without audio. FaceShield's
  lip-reading baseline trains on the **GRID audiovisual sentence corpus**
  (Cooke et al., "An audio-visual corpus for speech perception and automatic
  speech recognition") — a long-standing, freely-licensed public dataset of
  1000 sentences per talker across 34 talkers
  (https://spandh.dcs.shef.ac.uk/gridcorpus/). GRID sentences follow a fixed
  6-word grammar (command/color/preposition/letter/digit/adverb), so the
  baseline classifies each grammar slot independently rather than whole
  sentences (see `baselines/lipreading/grid_vocab.py` and `classifier.py`
  for the scoping rationale) — not a reimplementation of any specific
  published lip-reading model.

  **Fallback:** if GRID turns out not to work for this project (access,
  format, or framing issues), the original plan — scoped, self-recorded
  sentence clips, closed-set classification over whole sentences — is still
  available: `data_collection/record_session.py`'s `lipreading` mode and
  `docs/protocol.md`'s file-naming convention for it were kept for exactly
  this case.

- **Video-based keystroke/handwriting inference** — USENIX Security 2023,
  "Towards a General Video-based Keystroke Inference Attack" (self-supervised,
  cross-keyboard). Related leak category, discussed during planning but out
  of FaceShield's current scope (core channels are reflection + lip-reading).

## Stretch-module reference (not yet built)

- **Eyeglass / corneal reflection leakage** — Long et al., "Private Eye," 2022.
  Shows screen content can be recovered from reflections in a person's
  glasses or even bare cornea. Existing mitigations are crude (blur-based;
  Zoom ships a cartoon-glasses filter that blocks the reflection entirely
  rather than adaptively). If the stretch module is reached, the contribution
  there is an adaptive version that's less visually disruptive than a blanket
  blur or cartoon overlay.

## Research gap this project targets

Each attack above has been demonstrated and, where defenses exist at all,
defended **in isolation**. No published system defends the reflection leak
and the lip-reading leak together, in one trained model, despite both
signals coming from the same face in the same camera frame — that's
FaceShield's original contribution (see the "contribution" slide of the
RES300 proposal deck for the full framing).
