# Data Collection Protocol

## Who can be in the dataset

- Yourself, recorded with your own knowledge and consent — always fine.
- Any volunteer (classmate, friend) **only if** they've been told exactly what's
  recorded (their face, on camera, while using apps / reading sentences aloud),
  what it's used for (a RES300 research project on video-call privacy leaks),
  and they've agreed. Keep a simple written or emailed "yes, I consent" from
  anyone who isn't you — a text message is enough, just keep it.
- Nobody is recorded without knowing it. No hidden recording, no reusing old
  footage of someone who didn't agree to this specific use.

## What never goes in a session

- Real passwords, PINs, OTPs, or anything typed that actually matters.
- Real private conversations. Use scripted/neutral sentences only (see below).

## Two kinds of sessions

### A. Reflection sessions (for the app-identification leak)

Goal: capture how light reflected off your face/skin changes as you use
different on-screen apps, with the webcam framed like a normal video call.

1. Sit where you'd normally sit for a video call — similar lighting each time,
   but don't force a studio setup; some natural lighting variation is good for
   generalization later.
2. Pick 4–6 "apps" to cycle through per session (e.g. a code editor, a dark-mode
   terminal, a white document, a video player, a messaging app, a slide deck).
   Keep this label list consistent across sessions — it's your classification
   target.
3. Record ~45–60 seconds per app, looking at the screen as you normally would
   (not at the camera). Note the label and timestamp boundaries (the recording
   script does this for you — see below).
4. Repeat across a few days / lighting conditions. Aim for at least 8–10
   sessions (≈45–60 min of footage total) before touching the baseline model.

### B. Lip-reading: using the public GRID corpus instead of self-recording

The lip-reading baseline trains on the public GRID audiovisual sentence
corpus rather than self-recorded clips — see `docs/references.md` for what
it is and where to get it, and `baselines/lipreading/prepare_grid.py` for
converting a downloaded speaker's videos into training features. No consent
or recording work is needed for this channel: GRID is an existing,
freely-licensed research dataset, not footage of you or a volunteer.

`data_collection/record_session.py`'s `lipreading` mode and the file layout
below are kept as a fallback (see docs/references.md's "fallback" note) in
case GRID turns out not to be usable for this project — only follow it if
told to switch back.

## Minimum viable dataset before training the reflection baseline

- Reflection: ≥8 sessions × ≥4 app labels ≈ 30+ minutes labeled footage.

This is enough to get the reflection baseline training and producing a
first (likely rough) accuracy number — refine amount/variety after seeing
that number, not before.

## File naming (so the extraction scripts "just work")

```
data/raw/reflection/<session_id>/<app_label>_<take>.mp4
```

`data_collection/record_session.py` writes to this layout automatically.
If lip-reading self-recording is ever needed as a fallback, clips follow
`data/raw/lipreading/<clip_id>__<sentence_id>.mp4` with a matching
`sentences.csv`, exactly as the recording script already writes them.
