# Seed repeats (C3, full InstantSplat)

Seeds [0, 1, 2] (seed 0 = the paper runs). Same MASt3R output, settings and GPU type.

| Scene | Views | PSNR per seed | PSNR SD | PSNR range | SSIM SD | LPIPS SD |
|---|---|---|---|---|---|---|
| garden | 3 | 14.67 / 14.67 / 14.77 | 0.059 | 0.103 | 0.0009 | 0.0032 |
| garden | 6 | 17.78 / 17.60 / 17.85 | 0.127 | 0.247 | 0.0115 | 0.0044 |
| garden | 9 | 18.01 / 18.08 / 18.13 | 0.064 | 0.127 | 0.0052 | 0.0003 |
| bonsai | 3 | 14.33 / 14.64 / 14.67 | 0.189 | 0.341 | 0.0050 | 0.0044 |
| bonsai | 6 | 15.27 / 15.16 / 15.28 | 0.070 | 0.125 | 0.0022 | 0.0038 |
| bonsai | 9 | 16.56 / 16.52 / 16.55 | 0.021 | 0.040 | 0.0013 | 0.0034 |

Pooled SD: PSNR 0.104 dB, SSIM 0.0056, LPIPS 0.0036, rotation 0.008 deg.
SD of the difference between two single runs (x sqrt 2): PSNR 0.147 dB.
Compare with the paper's effects: poses (C1-C2) -0.20 dB, refinement (C3-C2) -0.04 dB, points (C3-C4) +1.27 dB.
