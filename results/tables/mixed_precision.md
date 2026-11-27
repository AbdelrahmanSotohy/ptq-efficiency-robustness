| Model             | Setting         | Top-1 (%)   | Agree w/ FP32 (%)   | Size (MB)   | Latency median (ms)   |
|:------------------|:----------------|:------------|:--------------------|:------------|:----------------------|
| MobileNetV3-Small | FP32            | 76.2        | 100.0               | 9.7         | 1.67                  |
| MobileNetV3-Small | keep 0 in FP32  | 1.4         | 1.8                 | 2.8         | 2.88                  |
| MobileNetV3-Small | keep 1 in FP32  | 2.3         | 2.4                 | 2.8         | 2.66                  |
| MobileNetV3-Small | keep 2 in FP32  | 66.7        | 76.8                | 2.8         | 2.41                  |
| MobileNetV3-Small | keep 4 in FP32  | 69.1        | 81.3                | 2.8         | 2.56                  |
| MobileNetV3-Small | keep 8 in FP32  | 71.3        | 82.6                | 3.0         | 2.87                  |
| MobileNetV3-Small | keep 16 in FP32 | 72.6        | 83.4                | 3.3         | 3.02                  |
| MobileNetV3-Large | FP32            | 86.7        | 100.0               | 20.9        | 3.92                  |
| MobileNetV3-Large | keep 0 in FP32  | 82.0        | 86.9                | 5.7         | 4.77                  |
| MobileNetV3-Large | keep 1 in FP32  | 84.7        | 90.3                | 5.7         | 5.34                  |
| MobileNetV3-Large | keep 2 in FP32  | 83.7        | 90.3                | 5.7         | 6.31                  |
| MobileNetV3-Large | keep 4 in FP32  | 84.5        | 89.6                | 5.7         | 6.19                  |
| MobileNetV3-Large | keep 8 in FP32  | 85.8        | 90.8                | 6.2         | 6.17                  |
| MobileNetV3-Large | keep 16 in FP32 | 87.0        | 92.3                | 6.9         | 6.71                  |
| EfficientNet-B0   | FP32            | 84.8        | 100.0               | 20.2        | 7.44                  |
| EfficientNet-B0   | keep 0 in FP32  | 25.4        | 26.9                | 5.9         | 7.35                  |
| EfficientNet-B0   | keep 1 in FP32  | 41.1        | 43.1                | 5.9         | 7.60                  |
| EfficientNet-B0   | keep 2 in FP32  | 55.6        | 59.9                | 5.9         | 6.89                  |
| EfficientNet-B0   | keep 4 in FP32  | 73.2        | 80.5                | 5.9         | 7.99                  |
| EfficientNet-B0   | keep 8 in FP32  | 76.3        | 82.5                | 7.2         | 8.24                  |
| EfficientNet-B0   | keep 16 in FP32 | 81.2        | 89.1                | 7.3         | 8.55                  |
