**Ablation 1 - geser label (seed 1)**

| Varian | N latih | N val | F1-makro val | Akurasi val |
|---|---|---|---|---|
| A0: tanpa geser (kondisi k) | 40 | 20 | 0.286 | 0.350 |
| A1: geser k+2 (Sprint 1) | 32 | 16 | 0.869 | 0.875 |

**Ablation 2 - representasi masukan (seed 1)**

| Varian | N latih | N val | F1-makro val | Akurasi val |
|---|---|---|---|---|
| P0: keypoint mentah (132 dim) | 32 | 16 | 0.869 | 0.875 |
| P1: token sudut pose (12 dim) | 32 | 16 | 0.869 | 0.875 |
