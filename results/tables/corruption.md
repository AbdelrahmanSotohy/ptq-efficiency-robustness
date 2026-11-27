| Model             | Variant                               | Clean   | Gaussian noise   | Gaussian blur   | Brightness   | Contrast   | JPEG   | Mean corrupted   | Relative drop (%)   |
|:------------------|:--------------------------------------|:--------|:-----------------|:----------------|:-------------|:-----------|:-------|:-----------------|:--------------------|
| MobileNetV3-Small | FP32                                  | 76.2    | 51.6             | 48.5            | 70.2         | 74.1       | 53.9   | 59.7             | 21.7                |
| MobileNetV3-Small | FP16                                  | 76.2    | 51.5             | 48.4            | 70.2         | 73.9       | 54.1   | 59.6             | 21.8                |
| MobileNetV3-Small | INT8 dynamic                          | 0.4     | 0.0              | 0.3             | 0.2          | 0.3        | 0.3    | 0.2              | n/a (collapsed)     |
| MobileNetV3-Small | INT8 static (per-tensor)              | 0.0     | 0.0              | 0.0             | 0.0          | 0.0        | 0.0    | 0.0              | n/a (collapsed)     |
| MobileNetV3-Small | INT8 static (per-channel)             | 1.4     | 1.2              | 0.3             | 1.6          | 0.1        | 1.0    | 0.8              | n/a (collapsed)     |
| MobileNetV3-Small | INT8 static (per-channel, percentile) | 2.6     | 2.2              | 0.8             | 5.2          | 0.8        | 2.0    | 2.2              | n/a (collapsed)     |
| MobileNetV3-Large | FP32                                  | 86.7    | 65.4             | 58.3            | 80.4         | 85.8       | 57.9   | 69.5             | 19.8                |
| MobileNetV3-Large | FP16                                  | 86.8    | 65.4             | 58.2            | 80.4         | 85.8       | 57.8   | 69.5             | 19.9                |
| MobileNetV3-Large | INT8 dynamic                          | 88.1    | 59.4             | 52.7            | 77.2         | 84.6       | 56.8   | 66.1             | 24.9                |
| MobileNetV3-Large | INT8 static (per-tensor)              | 80.7    | 58.0             | 45.4            | 73.5         | 63.7       | 54.4   | 59.0             | 26.9                |
| MobileNetV3-Large | INT8 static (per-channel)             | 82.0    | 61.6             | 46.7            | 77.4         | 70.8       | 55.4   | 62.4             | 23.9                |
| MobileNetV3-Large | INT8 static (per-channel, percentile) | 86.8    | 64.2             | 50.1            | 81.4         | 78.4       | 57.8   | 66.4             | 23.5                |
| ResNet-18         | FP32                                  | 77.2    | 51.9             | 51.6            | 70.3         | 62.4       | 55.0   | 58.2             | 24.6                |
| ResNet-18         | FP16                                  | 77.2    | 51.9             | 51.6            | 70.3         | 62.4       | 55.0   | 58.2             | 24.6                |
| ResNet-18         | INT8 dynamic                          | 77.4    | 51.0             | 52.0            | 70.0         | 62.1       | 54.6   | 58.0             | 25.1                |
| ResNet-18         | INT8 static (per-tensor)              | 77.3    | 51.5             | 52.5            | 69.7         | 62.6       | 55.6   | 58.4             | 24.5                |
| ResNet-18         | INT8 static (per-channel)             | 78.2    | 52.5             | 52.9            | 70.8         | 62.3       | 55.5   | 58.8             | 24.8                |
| ResNet-18         | INT8 static (per-channel, percentile) | 78.5    | 52.9             | 52.6            | 70.6         | 62.4       | 55.7   | 58.8             | 25.1                |
| EfficientNet-B0   | FP32                                  | 84.8    | 70.8             | 59.1            | 83.0         | 77.6       | 67.7   | 71.6             | 15.5                |
| EfficientNet-B0   | FP16                                  | 84.7    | 70.9             | 59.1            | 83.0         | 77.6       | 67.5   | 71.6             | 15.5                |
| EfficientNet-B0   | INT8 dynamic                          | 0.0     | 0.0              | 0.2             | 0.0          | 0.1        | 0.0    | 0.1              | n/a (collapsed)     |
| EfficientNet-B0   | INT8 static (per-tensor)              | 0.0     | 0.0              | 0.0             | 0.0          | 0.0        | 0.0    | 0.0              | n/a (collapsed)     |
| EfficientNet-B0   | INT8 static (per-channel)             | 25.4    | 17.4             | 8.1             | 27.5         | 4.1        | 13.6   | 14.1             | 44.4                |
| EfficientNet-B0   | INT8 static (per-channel, percentile) | 68.7    | 51.0             | 36.6            | 66.1         | 33.4       | 47.4   | 46.9             | 31.7                |
