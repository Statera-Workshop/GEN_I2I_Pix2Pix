# GEN_I2I_Pix2Pix

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 1).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | KITTI-STEP semantic map -> image, 96 x 320 |
| Verdict | **pass** - converged, closer to the real image than the mean image |
| Metric | val L1 (0-1) = **0.1839** (reference: chance / trivial baseline = 0.2324) |
| Training loss, first 10 % → last 10 % | 0.30588 → 0.16365 |
| Compute | 0.015 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 4/4 pass |

![training loss](results/curve.png)
![samples](results/samples.png)

## Notes

5027 train / 2981 val frames; steps 6000

## Method and Workshop deviations

See the docstring at the top of `code/i2i.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/i2i.py --model pix2pix
python - <<'EOF'
import json; print(json.load(open("runs/i2i_pix2pix/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
