# Assets and licences

| Asset | Origin | Licence / status |
|---|---|---|
| `assets/favicon.*`, `assets/icon-*.png`, `assets/apple-touch-icon.png` | designed for this project | MIT |
| `assets/images/*.png`, `models.gif` | screenshots of this application analysing synthetic clips | MIT |
| `examples/sample_*.mp4` | rendered by `scripts/make_test_clip.py` | MIT |
| `models_store/` | trained by `scripts/pretrain.py` on simulated data | MIT |
| `assets/coin_faces/*/v13*.png` | crops of a coin taken from the author's own phone clips (no hands or faces) | author's own material |
| `assets/coin_faces/*/web_100_millimes.png`, `assets/coin_textures/{heads,tails}.png` | **derived from two photographs of a Tunisian 100 millimes coin downloaded from the web; the original photographers and licence are unknown** | **not cleared for redistribution** |

**Before you publish the repository publicly**, either replace the two web-derived files with photographs you took yourself (see the Settings page and
`assets/coin_textures/`), or confirm the rights. The application falls back to a procedurally drawn coin face when the texture files are absent, and
works without the web-derived reference (the references cut from the author's clips are enough to read the author's coin).
