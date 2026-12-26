# Results on private hand-held clips

Measured with `python -m scripts.run_test_videos` on clips that are not distributed. Coin references are leave-one-clip-out.

| Video | Mode | Frames | fps | Tracked | Result | Why |
|---|---|---|---|---|---|---|
| 20261221_090740.mp4 | dice | 181 | 42 | 164/181 | 1 (98%) | 0.00 s of motion left (decaying); time-to-rest 0.52 s; time-to-rest 0.27 s; kinematic summary; object at rest: visible face is the outcome |
| 20261221_090831.mp4 | dice | 119 | 31 | 104/119 | 2 (96%) | 0.00 s of motion left (decaying); time-to-rest 0.52 s; time-to-rest 0.32 s; kinematic summary; object at rest: visible face is the outcome |
| 20261221_134658.mp4 | coin | 441 | 60 | 331/441 | Heads (78%) | resting face matched: heads 53 / tails 14 inliers over 24 frames |
| 20261221_134711.mp4 | coin | 291 | 60 | 276/291 | Tails (82%) | resting face matched: heads 12 / tails 58 inliers over 16 frames |
| 20261221_134724.mp4 | coin | 218 | 59 | 193/218 | UNDECIDED | resting face unreadable (matches heads 0, tails 0; the coin is too small or blurred in this clip) |
| 20261221_134733.mp4 | coin | 244 | 60 | 222/244 | UNDECIDED | resting face unreadable (matches heads 0, tails 0; the coin is too small or blurred in this clip) |
| 20261221_134742.mp4 | coin | 475 | 60 | 450/475 | Heads (80%) | resting face matched: heads 256 / tails 64 inliers over 22 frames |
| 20261221_134756_1.mp4 | coin | 823 | 60 | 748/823 | Tails (81%) | resting face matched: heads 72 / tails 320 inliers over 31 frames |
