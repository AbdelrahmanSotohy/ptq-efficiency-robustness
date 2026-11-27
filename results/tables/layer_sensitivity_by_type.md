| Model             | Layer type         | Layers   | Mean drop (points)   | Largest drop (points)   |
|:------------------|:-------------------|:---------|:---------------------|:------------------------|
| MobileNetV3-Small | first/last layer   | 3        | 24.63                | 74.7                    |
| MobileNetV3-Small | depthwise          | 11       | 6.66                 | 73.5                    |
| MobileNetV3-Small | squeeze-excitation | 18       | -0.04                | 0.0                     |
| MobileNetV3-Small | pointwise          | 22       | 0.26                 | 9.4                     |
| MobileNetV3-Large | first/last layer   | 3        | 0.63                 | 2.3                     |
| MobileNetV3-Large | depthwise          | 15       | 0.16                 | 0.8                     |
| MobileNetV3-Large | pointwise          | 30       | 0.19                 | 1.8                     |
| MobileNetV3-Large | squeeze-excitation | 16       | -0.03                | 0.3                     |
| EfficientNet-B0   | first/last layer   | 2        | 6.55                 | 13.1                    |
| EfficientNet-B0   | depthwise          | 16       | 1.36                 | 9.3                     |
| EfficientNet-B0   | squeeze-excitation | 32       | 0.00                 | 0.1                     |
| EfficientNet-B0   | pointwise          | 32       | 0.18                 | 2.8                     |
