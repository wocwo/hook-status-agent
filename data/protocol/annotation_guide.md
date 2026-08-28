# Tri-category safety-hook annotation protocol

Source: Chen Guanyu, *Real-time Detection of Safety Belt Hook Status for Construction Workers*, HKU DASE7099, 2026, §3.1.2 and Figure 3.7.

## Classes (mutually exclusive)

| Class | When to use |
|---|---|
| `Belt_Hooked` | Gate closed on a **certified** anchor; PFAS load path complete in-frame |
| `Belt_UnHooked` | Harness visible, hook free / on non-rated hardware / not on an anchor |
| `UnBelt_UnHooked` | No harness elements on the torso |

One instance = one worker (or clearly isolated hook if the worker is cropped). Do not double-box the same person.

## Decision flow

1. Harness visible? **No** → `UnBelt_UnHooked`.
2. Hook closed on a rated anchor? **Yes** → `Belt_Hooked`. **No** → `Belt_UnHooked`.

## Box rules (small objects)

- Zoom until the latch / D-ring is visible; hooks may be **&lt;32×32 px** in UAV frames.
- Box the **connector + attachment context** (hook plus the member it is / is not on), not the whole body, when the hook is resolvable.
- If only the harness is visible and the hook is off-frame, use `Belt_UnHooked` and tag `occluded`.

## Quality control

- Drop near-duplicates (pHash similarity ≥ 90%).
- Drop frames below 416×416 or with normalised gradient-variance blur &gt; 0.08.
- Senior-review: unlatched hooks **near** rated anchors (safety-critical and visually subtle).

## Do not label

Night, extreme crowding, and rigging-procedure sequences are out of dissertation scope. Queue them; do not invent a fourth class.
