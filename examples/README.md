# Examples

| File | What it is |
|---|---|
| `sample_dice.mp4` | synthetic die throw, 1280×720 at 120 fps, rendered by `scripts/make_test_clip.py die ... --seed 4 --bounce`; the die lands on **1** |
| `sample_coin_side.mp4` | synthetic side-on coin flip at 240 fps, cut at 60 % of the flight (`... coin ... --seed 50 --fps 240 --cut 0.6`); the coin lands on **Tails** |
| `analyze_clip.py` | runs the full pipeline on a clip without the GUI and prints JSON |

```bash
python examples/analyze_clip.py examples/sample_dice.mp4 --mode dice
python examples/analyze_clip.py examples/sample_coin_side.mp4 --mode coin --view side
```

Expected (measured): the die is read as **1** with about 96 %; the coin is **uncertain** (about 54 %, and here it leans to the wrong side). That is the intended
behaviour: a cut flip at this frame rate rarely holds enough information. These clips are synthetic, drawn with flat shading, and say nothing about accuracy on real footage.
