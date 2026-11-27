| Model             | Variant                               | Clean   | FGSM ε=1/255   | FGSM ε=2/255   | FGSM ε=4/255   | PGD ε=1/255   | PGD ε=2/255   | PGD ε=4/255   |
|:------------------|:--------------------------------------|:--------|:---------------|:---------------|:---------------|:--------------|:--------------|:--------------|
| MobileNetV3-Small | FP32                                  | 76.2    | 5.7            | 2.7            | 2.7            | 0.0           | 0.0           | 0.0           |
| MobileNetV3-Small | FP16                                  | 76.2    | 5.6            | 2.7            | 2.7            | 0.0           | 0.0           | 0.0           |
| MobileNetV3-Small | INT8 dynamic                          | 0.4     | 0.4            | 0.4            | 0.1            | 0.6           | 0.3           | 0.5           |
| MobileNetV3-Small | INT8 static (per-tensor)              | 0.0     | 0.0            | 0.0            | 0.0            | 0.0           | 0.0           | 0.0           |
| MobileNetV3-Small | INT8 static (per-channel)             | 1.4     | 1.2            | 0.9            | 0.9            | 0.6           | 0.5           | 0.2           |
| MobileNetV3-Small | INT8 static (per-channel, percentile) | 2.6     | 2.2            | 2.0            | 1.8            | 1.9           | 1.7           | 1.1           |
| MobileNetV3-Small | PyTorch FP32 (attack source)          | 76.2    | 5.7            | 2.7            | 2.7            | 0.0           | 0.0           | 0.0           |
| MobileNetV3-Large | FP32                                  | 86.7    | 7.4            | 4.8            | 4.1            | 0.0           | 0.0           | 0.0           |
| MobileNetV3-Large | FP16                                  | 86.8    | 7.4            | 4.8            | 4.1            | 0.1           | 0.0           | 0.0           |
| MobileNetV3-Large | INT8 dynamic                          | 88.1    | 14.1           | 7.2            | 5.5            | 3.3           | 0.1           | 0.0           |
| MobileNetV3-Large | INT8 static (per-tensor)              | 80.7    | 22.0           | 9.7            | 6.3            | 11.0          | 1.4           | 0.0           |
| MobileNetV3-Large | INT8 static (per-channel)             | 82.0    | 18.1           | 8.3            | 5.5            | 7.5           | 0.5           | 0.0           |
| MobileNetV3-Large | INT8 static (per-channel, percentile) | 86.8    | 15.1           | 7.1            | 5.0            | 3.4           | 0.1           | 0.0           |
| MobileNetV3-Large | PyTorch FP32 (attack source)          | 86.7    | 7.4            | 4.8            | 4.1            | 0.0           | 0.0           | 0.0           |
| ResNet-18         | FP32                                  | 77.2    | 6.5            | 2.8            | 2.5            | 0.6           | 0.2           | 0.0           |
| ResNet-18         | FP16                                  | 77.2    | 6.5            | 2.8            | 2.5            | 0.6           | 0.2           | 0.0           |
| ResNet-18         | INT8 dynamic                          | 77.4    | 7.6            | 3.5            | 2.4            | 0.7           | 0.2           | 0.0           |
| ResNet-18         | INT8 static (per-tensor)              | 77.3    | 7.4            | 3.7            | 2.7            | 0.7           | 0.2           | 0.0           |
| ResNet-18         | INT8 static (per-channel)             | 78.2    | 7.1            | 3.3            | 2.6            | 0.5           | 0.2           | 0.0           |
| ResNet-18         | INT8 static (per-channel, percentile) | 78.5    | 7.0            | 3.0            | 2.4            | 0.4           | 0.0           | 0.0           |
| ResNet-18         | PyTorch FP32 (attack source)          | 77.2    | 6.5            | 2.8            | 2.5            | 0.6           | 0.2           | 0.0           |
| EfficientNet-B0   | FP32                                  | 84.8    | 25.6           | 19.6           | 17.7           | 7.9           | 2.2           | 0.6           |
| EfficientNet-B0   | FP16                                  | 84.7    | 25.6           | 19.6           | 17.7           | 7.9           | 2.2           | 0.6           |
| EfficientNet-B0   | INT8 dynamic                          | 0.0     | 0.0            | 0.0            | 0.0            | 0.0           | 0.0           | 0.0           |
| EfficientNet-B0   | INT8 static (per-tensor)              | 0.0     | 0.0            | 0.1            | 0.0            | 0.0           | 0.0           | 0.0           |
| EfficientNet-B0   | INT8 static (per-channel)             | 25.4    | 21.2           | 17.3           | 12.6           | 19.2          | 13.8          | 8.8           |
| EfficientNet-B0   | INT8 static (per-channel, percentile) | 68.7    | 42.0           | 29.6           | 22.4           | 35.9          | 21.1          | 6.4           |
| EfficientNet-B0   | PyTorch FP32 (attack source)          | 84.8    | 25.6           | 19.6           | 17.7           | 7.9           | 2.2           | 0.6           |
