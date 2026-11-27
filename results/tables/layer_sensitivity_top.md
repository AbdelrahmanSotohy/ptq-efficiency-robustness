| Model             | Layer                  | Type       | Top-1 with only this layer in INT8   | Drop (points)   |
|:------------------|:-----------------------|:-----------|:-------------------------------------|:----------------|
| MobileNetV3-Small | features.0.0           | first conv | 1.5                                  | 74.7            |
| MobileNetV3-Small | features.1/block.0.0   | depthwise  | 2.7                                  | 73.5            |
| MobileNetV3-Small | features.2/block.0.0   | pointwise  | 66.8                                 | 9.4             |
| MobileNetV3-Small | features.2/block.1.0   | depthwise  | 72.6                                 | 3.6             |
| MobileNetV3-Small | features.1/block.2.0   | pointwise  | 75.8                                 | 0.4             |
| MobileNetV3-Large | features.0.0           | first conv | 84.4                                 | 2.3             |
| MobileNetV3-Large | features.2/block.0.0   | pointwise  | 84.9                                 | 1.8             |
| MobileNetV3-Large | features.2/block.2.0   | pointwise  | 85.7                                 | 1.0             |
| MobileNetV3-Large | features.2/block.1.0   | depthwise  | 85.9                                 | 0.8             |
| MobileNetV3-Large | features.14/block.1.0  | depthwise  | 85.9                                 | 0.8             |
| EfficientNet-B0   | features.0.0           | first conv | 71.7                                 | 13.1            |
| EfficientNet-B0   | features.1.0/block.0.0 | depthwise  | 75.5                                 | 9.3             |
| EfficientNet-B0   | features.3.0/block.1.0 | depthwise  | 77.4                                 | 7.4             |
| EfficientNet-B0   | features.2.0/block.0.0 | pointwise  | 82.0                                 | 2.8             |
| EfficientNet-B0   | features.7.0/block.0.0 | pointwise  | 83.5                                 | 1.3             |
