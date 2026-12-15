
### qwen: overall / short-path (text) / long-path SLO attainment

| rate | long ratio | seed | MPS | EDF+MPS | Temporal-only (no SM throttle) | Spatial-only (no rotation/cap) | Horizon + two-level 32 SM | HorizonServe |
|---|---|---|---|---|---|---|---|---|
| 1.2 | 0.6 | 1 | 0.45 / 1.00 / 0.06 † | 0.45 / 1.00 / 0.05 | 0.45 / 1.00 / 0.06 | 0.44 / 0.94 / 0.08 | 0.44 / 0.93 / 0.09 | 0.44 / 0.93 / 0.08 † |
| 1.6 | 0.3 | 1 | 0.82 / 1.00 / 0.42 | 0.82 / 1.00 / 0.42 | 0.83 / 1.00 / 0.45 | 0.90 / 0.89 / 0.92 | 0.91 / 0.91 / 0.92 | 0.89 / 0.88 / 0.92 |
| 1.6 | 0.3 | 2 | 0.91 / 1.00 / 0.67 | 0.91 / 1.00 / 0.68 | 0.91 / 1.00 / 0.69 | 0.95 / 0.93 / 1.00 | 0.94 / 0.92 / 0.99 | 0.95 / 0.93 / 1.00 |
| 1.8 | 0.3 | 1 | 0.73 / 1.00 / 0.11 | 0.73 / 1.00 / 0.10 | 0.73 / 1.00 / 0.10 | 0.70 / 0.84 / 0.36 | 0.73 / 0.89 / 0.36 | 0.73 / 0.87 / 0.40 |
| 1.8 | 0.3 | 2 | 0.77 / 1.00 / 0.19 | 0.77 / 1.00 / 0.19 | 0.77 / 1.00 / 0.19 | 0.85 / 0.87 / 0.78 | 0.85 / 0.87 / 0.77 | 0.84 / 0.86 / 0.77 |

### qwen: per-class attainment (class = output:input)


qwen rate 1.2, long ratio 0.6, seed 1

| policy | audio:a | audio:i | audio:t | audio:v | text:a | text:i | text:t | text:v | Thinker queue p95, text (s) | TPOT p50 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| MPS | 0.05 | 0.05 | 0.04 | 0.08 | 0.99 | 1.00 | 1.00 | 1.00 | 0.13 | 38.21 |
| EDF+MPS | 0.03 | 0.05 | 0.04 | 0.07 | 0.99 | 1.00 | 1.00 | 1.00 | 0.13 | 35.53 |
| Temporal-only (no SM throttle) | 0.02 | 0.06 | 0.05 | 0.07 | 0.99 | 1.00 | 1.00 | 1.00 | 0.14 | 34.14 |
| Spatial-only (no rotation/cap) | 0.05 | 0.07 | 0.10 | 0.09 | 0.99 | 0.94 | 0.92 | 0.93 | 0.29 | 58.84 |
| Horizon + two-level 32 SM | 0.05 | 0.07 | 0.12 | 0.10 | 0.97 | 0.91 | 0.89 | 0.96 | 0.33 | 59.06 |
| HorizonServe | 0.02 | 0.07 | 0.12 | 0.09 | 0.97 | 0.91 | 0.92 | 0.94 | 0.35 | 59.39 |

qwen rate 1.6, long ratio 0.3, seed 1

| policy | audio:a | audio:i | audio:t | audio:v | text:a | text:i | text:t | text:v | Thinker queue p95, text (s) | TPOT p50 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| MPS | 0.33 | 0.38 | 0.36 | 0.57 | 1.00 | 1.00 | 0.99 | 1.00 | 0.12 | 38.95 |
| EDF+MPS | 0.33 | 0.38 | 0.36 | 0.57 | 1.00 | 1.00 | 0.99 | 1.00 | 0.13 | 38.96 |
| Temporal-only (no SM throttle) | 0.34 | 0.39 | 0.36 | 0.65 | 1.00 | 1.00 | 1.00 | 1.00 | 0.12 | 40.63 |
| Spatial-only (no rotation/cap) | 0.90 | 0.89 | 0.89 | 0.97 | 0.95 | 0.88 | 0.84 | 0.88 | 0.43 | 60.13 |
| Horizon + two-level 32 SM | 0.84 | 0.92 | 0.90 | 1.00 | 0.96 | 0.90 | 0.86 | 0.90 | 0.42 | 60.46 |
| HorizonServe | 0.84 | 0.91 | 0.93 | 0.97 | 0.94 | 0.87 | 0.83 | 0.90 | 0.44 | 61.68 |

qwen rate 1.6, long ratio 0.3, seed 2

| policy | audio:a | audio:i | audio:t | audio:v | text:a | text:i | text:t | text:v | Thinker queue p95, text (s) | TPOT p50 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| MPS | 0.63 | 0.60 | 0.64 | 0.81 | 1.00 | 1.00 | 1.00 | 1.00 | 0.12 | 38.30 |
| EDF+MPS | 0.68 | 0.61 | 0.64 | 0.79 | 1.00 | 1.00 | 1.00 | 1.00 | 0.12 | 37.93 |
| Temporal-only (no SM throttle) | 0.63 | 0.63 | 0.69 | 0.79 | 1.00 | 1.00 | 1.00 | 1.00 | 0.13 | 38.30 |
| Spatial-only (no rotation/cap) | 0.98 | 1.00 | 1.00 | 1.00 | 0.98 | 0.92 | 0.83 | 0.97 | 0.32 | 59.99 |
| Horizon + two-level 32 SM | 0.98 | 0.99 | 1.00 | 1.00 | 0.99 | 0.90 | 0.83 | 0.97 | 0.31 | 59.60 |
| HorizonServe | 0.98 | 1.00 | 1.00 | 1.00 | 0.99 | 0.92 | 0.82 | 0.96 | 0.32 | 61.13 |

qwen rate 1.8, long ratio 0.3, seed 1

| policy | audio:a | audio:i | audio:t | audio:v | text:a | text:i | text:t | text:v | Thinker queue p95, text (s) | TPOT p50 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| MPS | 0.09 | 0.06 | 0.11 | 0.16 | 1.00 | 1.00 | 0.99 | 1.00 | 0.13 | 39.02 |
| EDF+MPS | 0.09 | 0.06 | 0.11 | 0.12 | 1.00 | 1.00 | 1.00 | 1.00 | 0.12 | 38.86 |
| Temporal-only (no SM throttle) | 0.09 | 0.06 | 0.11 | 0.15 | 1.00 | 1.00 | 1.00 | 1.00 | 0.12 | 39.31 |
| Spatial-only (no rotation/cap) | 0.33 | 0.34 | 0.33 | 0.44 | 0.87 | 0.82 | 0.78 | 0.88 | 1.29 | 66.04 |
| Horizon + two-level 32 SM | 0.30 | 0.33 | 0.35 | 0.44 | 0.95 | 0.88 | 0.78 | 0.94 | 0.46 | 64.84 |
| HorizonServe | 0.35 | 0.39 | 0.37 | 0.49 | 0.93 | 0.83 | 0.76 | 0.95 | 0.58 | 66.97 |

qwen rate 1.8, long ratio 0.3, seed 2

| policy | audio:a | audio:i | audio:t | audio:v | text:a | text:i | text:t | text:v | Thinker queue p95, text (s) | TPOT p50 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| MPS | 0.15 | 0.20 | 0.17 | 0.22 | 1.00 | 0.99 | 0.99 | 1.00 | 0.12 | 38.41 |
| EDF+MPS | 0.17 | 0.19 | 0.17 | 0.22 | 1.00 | 0.99 | 0.99 | 1.00 | 0.13 | 38.99 |
| Temporal-only (no SM throttle) | 0.17 | 0.20 | 0.16 | 0.22 | 1.00 | 0.99 | 0.99 | 1.00 | 0.13 | 39.33 |
| Spatial-only (no rotation/cap) | 0.76 | 0.67 | 0.72 | 0.95 | 0.92 | 0.88 | 0.78 | 0.93 | 0.66 | 65.44 |
| Horizon + two-level 32 SM | 0.74 | 0.69 | 0.74 | 0.91 | 0.92 | 0.88 | 0.76 | 0.94 | 0.62 | 63.94 |
| HorizonServe | 0.76 | 0.67 | 0.75 | 0.88 | 0.92 | 0.85 | 0.76 | 0.92 | 0.69 | 65.47 |

### qwen: paired per-request effect vs MPS (same trace): requests gained / lost

| rate | long ratio | seed | EDF+MPS | Temporal-only (no SM throttle) | Spatial-only (no rotation/cap) | Horizon + two-level 32 SM | HorizonServe |
|---|---|---|---|---|---|---|---|
| 1.2 | 0.6 | 1 | +2 / −5 | +3 / −4 | +9 / −16 | +13 / −21 | +12 / −22 |
| 1.6 | 0.3 | 1 | +2 / −2 | +11 / −2 | +141 / −71 | +143 / −60 | +142 / −75 |
| 1.6 | 0.3 | 2 | +4 / −1 | +7 / −3 | +85 / −48 | +84 / −53 | +85 / −51 |
| 1.8 | 0.3 | 1 | +3 / −4 | +3 / −2 | +81 / −116 | +81 / −81 | +95 / −95 |
| 1.8 | 0.3 | 2 | +2 / −2 | +3 / −4 | +176 / −94 | +176 / −95 | +174 / −104 |

### bagel: overall / short-path (text) / long-path SLO attainment

| rate | long ratio | seed | MPS | EDF+MPS | Temporal-only (no SM throttle) | Spatial-only (no rotation/cap) | Horizon + two-level 32 SM | HorizonServe |
|---|---|---|---|---|---|---|---|---|
| 1.0 | 0.6 | 1 | 0.33 / 0.75 / 0.04 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 † | 0.00 / 0.00 / 0.00 † | 0.33 / 0.74 / 0.04 |
| 1.2 | 0.3 | 1 | 0.81 / 0.75 / 0.97 | 0.85 / 0.81 / 0.96 | 0.85 / 0.82 / 0.95 | 0.81 / 0.74 / 0.97 | 0.66 / 0.55 / 0.96 | 0.78 / 0.70 / 0.98 |
| 1.2 | 0.3 | 2 | 0.85 / 0.82 / 0.92 | 0.83 / 0.78 / 0.94 | 0.86 / 0.83 / 0.93 | 0.79 / 0.73 / 0.94 | 0.59 / 0.47 / 0.86 | 0.79 / 0.72 / 0.96 |
| 1.2 | 0.3 | 3 | 0.75 / 0.80 / 0.66 | 0.75 / 0.79 / 0.65 | 0.78 / 0.81 / 0.71 | 0.72 / 0.70 / 0.74 | 0.56 / 0.51 / 0.68 | 0.77 / 0.75 / 0.81 |
| 1.4 | 0.3 | 1 | 0.72 / 0.73 / 0.69 | 0.74 / 0.78 / 0.65 | 0.78 / 0.80 / 0.72 | 0.68 / 0.63 / 0.79 | 0.45 / 0.36 / 0.69 | 0.66 / 0.61 / 0.80 |
| 1.4 | 0.3 | 2 | 0.60 / 0.71 / 0.35 | 0.71 / 0.77 / 0.56 | 0.64 / 0.73 / 0.41 | 0.66 / 0.63 / 0.72 | 0.36 / 0.29 / 0.53 | 0.61 / 0.59 / 0.65 |
| 1.4 | 0.3 | 3 | 0.57 / 0.74 / 0.17 | 0.50 / 0.73 / 0.00 † | 0.59 / 0.76 / 0.19 | 0.53 / 0.60 / 0.36 | 0.28 / 0.29 / 0.26 | 0.50 / 0.61 / 0.25 |

### bagel: per-class attainment (class = output:input)


bagel rate 1.0, long ratio 0.6, seed 1

| policy | image:i | image:t | text:i | text:t | Thinker queue p95, text (s) | TPOT p50 (ms) |
|---|---|---|---|---|---|---|
| MPS | 0.05 | 0.04 | 0.81 | 0.68 | 0.43 | 20.82 |
| EDF+MPS | 0.00 | 0.00 | 0.00 | 0.00 | – | – |
| Temporal-only (no SM throttle) | 0.00 | 0.00 | 0.00 | 0.00 | – | – |
| Spatial-only (no rotation/cap) | 0.00 | 0.00 | 0.00 | 0.00 | – | – |
| Horizon + two-level 32 SM | 0.00 | 0.00 | 0.00 | 0.00 | – | – |
| HorizonServe | 0.04 | 0.04 | 0.84 | 0.64 | 0.58 | 28.92 |

bagel rate 1.2, long ratio 0.3, seed 1

| policy | image:i | image:t | text:i | text:t | Thinker queue p95, text (s) | TPOT p50 (ms) |
|---|---|---|---|---|---|---|
| MPS | 1.00 | 0.94 | 0.90 | 0.59 | 0.73 | 30.18 |
| EDF+MPS | 0.99 | 0.93 | 0.96 | 0.65 | 0.51 | 25.68 |
| Temporal-only (no SM throttle) | 0.99 | 0.91 | 0.97 | 0.66 | 0.46 | 27.01 |
| Spatial-only (no rotation/cap) | 0.99 | 0.94 | 0.88 | 0.61 | 0.59 | 29.40 |
| Horizon + two-level 32 SM | 0.97 | 0.94 | 0.63 | 0.47 | 1.38 | 55.82 |
| HorizonServe | 1.00 | 0.95 | 0.84 | 0.56 | 0.57 | 39.98 |

bagel rate 1.2, long ratio 0.3, seed 2

| policy | image:i | image:t | text:i | text:t | Thinker queue p95, text (s) | TPOT p50 (ms) |
|---|---|---|---|---|---|---|
| MPS | 0.95 | 0.89 | 0.92 | 0.71 | 0.51 | 23.59 |
| EDF+MPS | 0.96 | 0.92 | 0.89 | 0.68 | 0.56 | 26.38 |
| Temporal-only (no SM throttle) | 0.97 | 0.90 | 0.95 | 0.72 | 0.43 | 25.30 |
| Spatial-only (no rotation/cap) | 0.97 | 0.92 | 0.82 | 0.65 | 0.63 | 28.78 |
| Horizon + two-level 32 SM | 0.92 | 0.82 | 0.50 | 0.43 | 1.86 | 59.81 |
| HorizonServe | 0.99 | 0.94 | 0.80 | 0.64 | 0.62 | 32.17 |

bagel rate 1.2, long ratio 0.3, seed 3

| policy | image:i | image:t | text:i | text:t | Thinker queue p95, text (s) | TPOT p50 (ms) |
|---|---|---|---|---|---|---|
| MPS | 0.79 | 0.53 | 0.90 | 0.70 | 0.67 | 27.79 |
| EDF+MPS | 0.73 | 0.56 | 0.90 | 0.69 | 0.68 | 27.52 |
| Temporal-only (no SM throttle) | 0.81 | 0.62 | 0.94 | 0.70 | 0.52 | 28.79 |
| Spatial-only (no rotation/cap) | 0.87 | 0.61 | 0.79 | 0.63 | 0.87 | 33.62 |
| Horizon + two-level 32 SM | 0.76 | 0.60 | 0.54 | 0.49 | 2.23 | 61.01 |
| HorizonServe | 0.92 | 0.70 | 0.86 | 0.66 | 0.72 | 35.61 |

bagel rate 1.4, long ratio 0.3, seed 1

| policy | image:i | image:t | text:i | text:t | Thinker queue p95, text (s) | TPOT p50 (ms) |
|---|---|---|---|---|---|---|
| MPS | 0.77 | 0.60 | 0.88 | 0.57 | 0.91 | 32.24 |
| EDF+MPS | 0.72 | 0.56 | 0.94 | 0.61 | 0.58 | 29.22 |
| Temporal-only (no SM throttle) | 0.78 | 0.64 | 0.98 | 0.62 | 0.46 | 34.08 |
| Spatial-only (no rotation/cap) | 0.86 | 0.69 | 0.75 | 0.50 | 1.34 | 38.44 |
| Horizon + two-level 32 SM | 0.73 | 0.63 | 0.43 | 0.28 | 5.67 | 95.10 |
| HorizonServe | 0.87 | 0.72 | 0.73 | 0.48 | 1.08 | 46.68 |

bagel rate 1.4, long ratio 0.3, seed 2

| policy | image:i | image:t | text:i | text:t | Thinker queue p95, text (s) | TPOT p50 (ms) |
|---|---|---|---|---|---|---|
| MPS | 0.40 | 0.32 | 0.83 | 0.59 | 0.97 | 30.92 |
| EDF+MPS | 0.60 | 0.53 | 0.88 | 0.66 | 0.61 | 25.96 |
| Temporal-only (no SM throttle) | 0.46 | 0.36 | 0.85 | 0.62 | 0.92 | 30.82 |
| Spatial-only (no rotation/cap) | 0.79 | 0.66 | 0.72 | 0.54 | 1.24 | 33.02 |
| Horizon + two-level 32 SM | 0.57 | 0.50 | 0.33 | 0.25 | 16.10 | 109.09 |
| HorizonServe | 0.68 | 0.62 | 0.69 | 0.49 | 2.04 | 47.70 |

bagel rate 1.4, long ratio 0.3, seed 3

| policy | image:i | image:t | text:i | text:t | Thinker queue p95, text (s) | TPOT p50 (ms) |
|---|---|---|---|---|---|---|
| MPS | 0.21 | 0.13 | 0.85 | 0.64 | 2.33 | 29.73 |
| EDF+MPS | 0.00 | 0.01 | 0.86 | 0.61 | 1.05 | 29.46 |
| Temporal-only (no SM throttle) | 0.24 | 0.15 | 0.88 | 0.65 | 1.07 | 29.78 |
| Spatial-only (no rotation/cap) | 0.47 | 0.25 | 0.69 | 0.51 | 3.53 | 37.49 |
| Horizon + two-level 32 SM | 0.32 | 0.19 | 0.29 | 0.28 | 31.24 | 102.93 |
| HorizonServe | 0.32 | 0.18 | 0.72 | 0.52 | 1.94 | 44.48 |

### bagel: paired per-request effect vs MPS (same trace): requests gained / lost

| rate | long ratio | seed | EDF+MPS | Temporal-only (no SM throttle) | Spatial-only (no rotation/cap) | Horizon + two-level 32 SM | HorizonServe |
|---|---|---|---|---|---|---|---|
| 1.0 | 0.6 | 1 | +0 / −200 | +0 / −200 | +0 / −200 | +0 / −200 | +32 / −35 |
| 1.2 | 0.3 | 1 | +32 / −3 | +42 / −10 | +23 / −25 | +11 / −115 | +25 / −48 |
| 1.2 | 0.3 | 2 | +6 / −18 | +27 / −15 | +7 / −45 | +10 / −196 | +23 / −62 |
| 1.2 | 0.3 | 3 | +18 / −25 | +49 / −28 | +23 / −53 | +31 / −176 | +62 / −50 |
| 1.4 | 0.3 | 1 | +36 / −17 | +63 / −14 | +34 / −69 | +17 / −239 | +53 / −99 |
| 1.4 | 0.3 | 2 | +91 / −4 | +71 / −43 | +104 / −59 | +59 / −263 | +103 / −101 |
| 1.4 | 0.3 | 3 | +11 / −64 | +52 / −34 | +54 / −89 | +35 / −286 | +55 / −110 |

† failed audit:

- edf_mps_r1.4_p0.3_s3_d600_mm0_wlpaper: {"server_log_clean": false, "server_log_failures": {"Timeout waiting for KV cache": 22, "Unexpected error pre-processing": 0, "Missing connector payload": 0, "Failed on request": 0}, "text_kv_swept": 668, "error_count": 0, "pass": false}
- fixed_sm-fx32_r1.0_p0.6_s1_d600_mm0_wlpaper: {"server_log_failures": {"Timeout waiting for KV cache": 0, "Unexpected error pre-processing": 0, "Missing connector payload": 0, "Failed on request": 0}, "gc_limited_steps_nonzero": false, "shm_pulses_nonzero": false, "error_count": 0, "pass": false}
- spatial_only_r1.0_p0.6_s1_d600_mm0_wlpaper: {"server_log_failures": {"Timeout waiting for KV cache": 0, "Unexpected error pre-processing": 0, "Missing connector payload": 0, "Failed on request": 0}, "gc_limited_steps_nonzero": false, "shm_pulses_nonzero": false, "nvml_samples_nonzero": false, "error_count": 0, "pass": false}
- horizon_r1.2_p0.6_s1_d600_mm0_wlpaper: {"drained_info": false, "server_log_clean": false, "server_log_failures": {"Timeout waiting for KV cache": 0, "Unexpected error pre-processing": 0, "Missing connector payload": 4, "Failed on request": 1}, "text_kv_swept": 0, "error_count": 1, "no_errors": false, "pass": false}
- mps_r1.2_p0.6_s1_d600_mm0_wlpaper: {"drained_info": false, "server_log_clean": false, "server_log_failures": {"Timeout waiting for KV cache": 0, "Unexpected error pre-processing": 0, "Missing connector payload": 12, "Failed on request": 3}, "text_kv_swept": 0, "error_count": 3, "no_errors": false, "pass": false}
