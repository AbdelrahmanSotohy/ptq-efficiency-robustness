| Recipe (top-1 %)                                           | MobileNetV3-Small   | MobileNetV3-Large   | ResNet-18   | EfficientNet-B0   |
|:-----------------------------------------------------------|:--------------------|:--------------------|:------------|:------------------|
| FP32 reference                                             | 76.2                | 86.7                | 77.2        | 84.8              |
| INT8 weights only, per-tensor                              | 0.1                 | 87.0                | 77.1        | 0.0               |
| INT8 weights only, per-channel                             | 77.6                | 87.9                | 78.0        | 84.5              |
| INT8 activations only (16-bit weights), MinMax             | 2.0                 | 80.2                | 77.8        | 26.2              |
| INT8 weights + activations, per-tensor, MinMax             | 0.0                 | 80.7                | 77.3        | 0.0               |
| INT8 weights + activations, per-channel, MinMax            | 1.4                 | 82.0                | 78.2        | 25.4              |
| INT8 weights + activations, per-channel, entropy (KL)      | 10.5                | 77.9                | 63.4        | 76.2              |
| INT8 weights + activations, per-channel, percentile 99.999 | 2.6                 | 86.8                | 78.5        | 68.7              |
| As per-channel MinMax, but only Conv/Gemm layers quantized | 0.9                 | 79.9                | 77.9        | 23.4              |
