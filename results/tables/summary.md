| Model             | Variant                               | Size (MB)   | Clean top-1 (%)   | Latency (ms)   | Top-1 under corruptions (%)   | Top-1 under PGD ε=1/255 (%)   |
|:------------------|:--------------------------------------|:------------|:------------------|:---------------|:------------------------------|:------------------------------|
| MobileNetV3-Small | FP32                                  | 9.7         | 76.2              | 1.66           | 59.7                          | 0.0                           |
| MobileNetV3-Small | FP16                                  | 4.9         | 76.2              | 1.54           | 59.6                          | 0.0                           |
| MobileNetV3-Small | INT8 dynamic                          | 2.6         | 0.4               | 13.99          | 0.2                           | 0.6                           |
| MobileNetV3-Small | INT8 static (per-tensor)              | 2.6         | 0.0               | 2.58           | 0.0                           | 0.0                           |
| MobileNetV3-Small | INT8 static (per-channel)             | 2.8         | 1.4               | 2.59           | 0.8                           | 0.6                           |
| MobileNetV3-Small | INT8 static (per-channel, percentile) | 2.8         | 2.6               | 2.52           | 2.2                           | 1.9                           |
| MobileNetV3-Large | FP32                                  | 20.9        | 86.7              | 3.53           | 69.5                          | 0.0                           |
| MobileNetV3-Large | FP16                                  | 10.5        | 86.8              | 3.46           | 69.5                          | 0.1                           |
| MobileNetV3-Large | INT8 dynamic                          | 5.5         | 88.1              | 27.40          | 66.1                          | 3.3                           |
| MobileNetV3-Large | INT8 static (per-tensor)              | 5.5         | 80.7              | 4.31           | 59.0                          | 11.0                          |
| MobileNetV3-Large | INT8 static (per-channel)             | 5.7         | 82.0              | 4.40           | 62.4                          | 7.5                           |
| MobileNetV3-Large | INT8 static (per-channel, percentile) | 5.7         | 86.8              | 4.52           | 66.4                          | 3.4                           |
| ResNet-18         | FP32                                  | 44.6        | 77.2              | 13.22          | 58.2                          | 0.6                           |
| ResNet-18         | FP16                                  | 22.3        | 77.2              | 13.32          | 58.2                          | 0.6                           |
| ResNet-18         | INT8 dynamic                          | 11.2        | 77.4              | 23.39          | 58.0                          | 0.7                           |
| ResNet-18         | INT8 static (per-tensor)              | 11.2        | 77.3              | 5.09           | 58.4                          | 0.7                           |
| ResNet-18         | INT8 static (per-channel)             | 11.3        | 78.2              | 5.10           | 58.8                          | 0.5                           |
| ResNet-18         | INT8 static (per-channel, percentile) | 11.3        | 78.5              | 5.03           | 58.8                          | 0.4                           |
| EfficientNet-B0   | FP32                                  | 20.2        | 84.8              | 7.24           | 71.6                          | 7.9                           |
| EfficientNet-B0   | FP16                                  | 10.2        | 84.7              | 7.24           | 71.6                          | 7.9                           |
| EfficientNet-B0   | INT8 dynamic                          | 5.4         | 0.0               | 49.27          | 0.1                           | 0.0                           |
| EfficientNet-B0   | INT8 static (per-tensor)              | 5.5         | 0.0               | 7.01           | 0.0                           | 0.0                           |
| EfficientNet-B0   | INT8 static (per-channel)             | 5.9         | 25.4              | 7.01           | 14.1                          | 19.2                          |
| EfficientNet-B0   | INT8 static (per-channel, percentile) | 5.9         | 68.7              | 7.11           | 46.9                          | 35.9                          |
