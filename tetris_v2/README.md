# Tetris Context-Spatial V2 starter

Extract ZIP so `tetris_v2/` is importable from its parent. PyTorch and NumPy required. No model weights included. This is a tested standalone implementation, not a patch already integrated into GitHub.

## Files
- `context_spatial_v2.py`: bounded FiLM residual CNN, 64 channels, 16-channel spatial compression, directional extraction, configurable piece encoding, optional residual cross/self attention, optional auxiliary output heads, frozen champion correction, strict config-tagged weight I/O.
- `legacy_context_spatial.py`: previous reference implementation including ClassicOnehot (used to reconstruct champions).
- `migrate.py`: weights-only checkpoint migration CLI, refuses overwrite.
- `test_v2.py`: standalone tests.
- `AGENT_INSTRUCTIONS.md`: integration, verification gates, experiment protocol.

## Run from parent folder (PowerShell)
```
$env:CHAMPION_1 = 'C:\path\model_step10000.pth'
$env:CHAMPION_2 = 'C:\path\model_step5000.pth'
python -m tetris_v2.test_v2
python -m tetris_v2.migrate $env:CHAMPION_1 logs/champion1_v2.pth --encoding mask
python -m tetris_v2.migrate $env:CHAMPION_2 logs/champion2_v2.pth --encoding mask
```
For onehot control add `--encoding onehot --no-cross`. For mask-only use `--encoding mask --no-cross`. `--self-attention` enables optional board self attention. Do not overwrite sources. These new weights need repository factory support before use with existing training/evaluation scripts.

```python
from tetris_v2.context_spatial_v2 import ContextSpatialV2, ChampionResidualV2
model = ContextSpatialV2(width=64, encoding='mask', cross_attention=True)
model = ChampionResidualV2.from_checkpoint('model_step10000.pth', encoding='mask')
```
Inputs board (B,1,20,10), scalars (B,S), action (B,5); scalar output (B,1). Standard IDs map to spawn masks in a 5x5 canvas. For geometry-only encoders, `forward_geometry` accepts external masks (B,8,5,5) and status (B,8,2) with empty/unknown flags. This does NOT make the simulator compatible with novel pieces. Queue positions are learned embeddings; rotation is still a scalar. No explicit correlation maps implemented. Auxiliary outputs are untrained raw values; no label generator or auxiliary losses supplied. No PPO, distillation, manager or long training implementation.

## CPU verification performed
PyTorch 2.10 CPU: 5 unittest methods passed, both actual uploaded checkpoints tested. Six configurations forward/backward; zero initial residual difference and frozen base verified; attention identity and output-projection gradient; external mask parity and custom mask finite forward; config/weights roundtrip; target deepcopy. Synthetic observations only, no real-game parity, GPU benchmark, full trainer resume, ONNX export or competitive evaluation performed.

| Configuration | Parameters |
|---|---:|
| onehot no attention | 1,358,161 |
| flat no attention | 1,359,313 |
| mask no attention | 1,390,193 |
| mask cross | 1,407,089 |
| mask cross + self | 1,423,985 |
| hybrid cross | 1,407,665 |

Counts at 52 scalars, width64, compression16, auxiliary disabled. Champion residual adds 3,492,162 frozen parameters. Attention zero initialization preserves module input, not guaranteed training stability. Scratch V2 has different features from V1 even with onehot. Use separate V1 control if comparing compression/FiLM alone.
