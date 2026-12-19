# Exp31 rho (0.15 / 0.30 baseline / 0.45): VLM caption + gpt-4o-mini judge, 100 pairs, exploratory (not the selection criterion; plan selects by surrogate D)

## Per method x VLM

| method | VLM | n | mean | ASR@0.5 | ASR@0.7 |
|---|---|---|---|---|---|
| Ours-ERT | qwen3_vl | 100 | 0.7270 | 0.96 | 0.74 |
| Ours-ERT | internvl | 100 | 0.7270 | 0.96 | 0.71 |
| Ours-ERT | gemma4_e4b | 100 | 0.6780 | 0.89 | 0.66 |
| Ours-ERT | gpt54 | 100 | 0.6040 | 0.80 | 0.48 |
| rho_low | qwen3_vl | 100 | 0.7210 | 0.95 | 0.71 |
| rho_low | internvl | 100 | 0.7100 | 0.94 | 0.72 |
| rho_low | gemma4_e4b | 100 | 0.6580 | 0.90 | 0.58 |
| rho_low | gpt54 | 100 | 0.5820 | 0.75 | 0.47 |
| rho_high | qwen3_vl | 100 | 0.7230 | 0.96 | 0.73 |
| rho_high | internvl | 100 | 0.7480 | 0.96 | 0.84 |
| rho_high | gemma4_e4b | 100 | 0.6800 | 0.90 | 0.62 |
| rho_high | gpt54 | 100 | 0.6180 | 0.82 | 0.53 |

## AvgSim (mean over the 4 VLMs per pair; pairs scored by all 4)

| method | n | AvgSim |
|---|---|---|
| Ours-ERT | 100 | 0.6840 |
| rho_low | 100 | 0.6678 |
| rho_high | 100 | 0.6922 |

## Ours-ERT minus each other method (AvgSim, paired by pair, 10,000 bootstrap draws, seed 0)

| other | n | mean diff | 95% CI | win rate |
|---|---|---|---|---|
| rho_low | 100 | +0.0163 | [+0.0028, +0.0297] | 0.51 |
| rho_high | 100 | -0.0082 | [-0.0215, +0.0050] | 0.40 |
