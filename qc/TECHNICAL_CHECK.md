# Step 5 technical check (resources and reproducibility; no parameter change)

Run at commit 686c3061 with the frozen config (SHA-256 764be8f8…f01e). Outputs are in `results/technical_check/` (git-ignored). The estimand values of these runs were not analysed or summarised, and no configuration value was changed.

| check | setting | result |
|---|---|---|
| wall time | cells 0 and 71, R = 10 000, 2 workers | 4.0 s and 3.0 s per cell; 4.1 s wall |
| peak memory | same | 122 MB RSS |
| output size | cell 0, R = 10 000 | 0.9 MB compressed npz (24 arrays) |
| determinism | cell 0 rerun with 1 worker | all 24 arrays bit-identical (`np.array_equal`, NaN-aware) |
| projection, main run | 72 cells × R = 40 000 on 2 CPUs | about 72 × 16 s / 2 ≈ 10 min, about 0.3 GB on disk; 71 GB free |

Reproducibility rests on keyed streams: `SeedSequence(master_seed, spawn_key=(cell, chunk, stream, election))`. Results therefore do not depend on worker count or scheduling. They do depend on `chunk_size` (frozen at 10 000), which is part of the config.
