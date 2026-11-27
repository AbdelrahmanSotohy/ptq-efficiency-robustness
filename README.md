# Efficiency vs. Robustness: Post-Training Quantization of Image Classifiers

This project measures what happens when pretrained image classifiers are made smaller with post-training quantization (FP16 and INT8, no retraining). For four models it compares accuracy, file size, CPU speed, and robustness to image corruptions and adversarial attacks. It also finds out why INT8 breaks two of the four models.

## Method

- **Models:** MobileNetV3-Small, MobileNetV3-Large, ResNet-18 and EfficientNet-B0, with the pretrained ImageNet weights from torchvision (`IMAGENET1K_V1`).
- **Data:** [Imagenette](https://github.com/fastai/imagenette) (`imagenette2-320`), a 10-class subset of ImageNet. The 10 classes are mapped to their ImageNet class numbers, so the models are used unchanged. All results use a fixed random set of 1,000 validation images (100 per class, seed 0). 200 training images are used only to calibrate INT8.
- **Variants:** each model is exported to ONNX and converted with ONNX Runtime 1.32 into FP16, INT8 dynamic, and INT8 static (QDQ format) with per-tensor weights, per-channel weights, or per-channel weights with percentile calibration.
- **Experiment 1, efficiency:** top-1 and top-5 accuracy, file size, latency at batch size 1 (median of 200 runs after 20 warm-up runs, 4 threads), throughput and memory.
- **Experiment 2, corruptions:** Gaussian noise, Gaussian blur, brightness, contrast and JPEG compression, each at 3 levels.
- **Experiment 3, adversarial attacks:** FGSM and PGD (10 steps) at ε = 1/255, 2/255 and 4/255. ONNX Runtime has no gradients, so the attacks are made on the FP32 PyTorch model and the same images are given to every variant (a transfer attack).
- **Follow-up study:** quantize weights only or activations only, compare three calibration methods (MinMax, entropy, percentile), quantize one layer at a time to find the sensitive layers, and keep the most sensitive layers in FP32 (mixed precision).
- **Tools:** Python 3.11, PyTorch 2.15 (CPU), torchvision 0.29, ONNX 1.23, ONNX Runtime 1.32, NumPy, pandas, Matplotlib.

## Results

All numbers below are read from the CSV files in [results/](results/) by `scripts/make_report.py`. Latency is the median time for one image on the CPU.

<!-- table:summary -->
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
<!-- /table:summary -->

Main findings:

1. **INT8 worked well only for ResNet-18.** Static per-channel INT8 made ResNet-18 4.0 times smaller (44.6 → 11.3 MB) and 2.6 times faster (13.2 → 5.1 ms) with the same accuracy (77.2% → 78.2%). On the three mobile models, static INT8 gave no real speed-up on this CPU (between 3% faster and 56% slower than FP32). FP16 halved every file size, kept accuracy within 0.1 points, and stayed within 8% of FP32 speed.
2. **INT8 broke MobileNetV3-Small and EfficientNet-B0, and the cause is in the first layers.** With the standard settings, MobileNetV3-Small fell from 76.2% to 1.4% and EfficientNet-B0 from 84.8% to 25.4%. Quantizing only the first convolution of MobileNetV3-Small already drops it to 1.5%. One channel of that layer's output reaches about 99 while half of the channels stay below 6, so with one 8-bit scale for the whole tensor, 4 of its 16 channels are rounded away. Keeping the 2 most sensitive layers in FP32 brings MobileNetV3-Small back to 66.7%; keeping 16 layers brings EfficientNet-B0 back to 81.2%.
3. **Quantized models were not easier to attack, but some were less robust to corruptions.** Attacks made on the FP32 model never worked better on the INT8 models. MobileNetV3-Large in INT8 lost more accuracy under corruptions than in FP32 (mean 66.4% vs. 69.5% with percentile calibration), even when its clean accuracy was the same.

Mixed precision (follow-up study): the most sensitive layers are kept in FP32 and the rest is INT8.

<!-- table:mixed_precision -->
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
<!-- /table:mixed_precision -->

The latency in this table was measured in a different session from the main table, so compare it only with the FP32 row inside this table. More tables (per corruption, per attack strength, per layer) are in [results/tables/](results/tables/), and a longer write-up is in [report/technical_report.md](report/technical_report.md).

![Accuracy vs. CPU latency](figures/accuracy_vs_latency.png)

![Accuracy drop per corruption](figures/corruption_drop.png)

![Accuracy under transfer attacks](figures/accuracy_vs_epsilon.png)

![Accuracy drop when one layer is quantized](figures/layer_sensitivity.png)

![Mixed precision](figures/mixed_precision.png)

## How to reproduce

**Hardware and OS used:** Windows 11 laptop, CPU only (Intel Core i7, 16 GB RAM). No GPU is needed. You need Python 3.11 and about 3 GB of free disk space.

**1. Set up the environment** (Windows PowerShell, inside the repository folder):

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

On Linux or macOS use `python3.11 -m venv .venv` and replace `.venv\Scripts\python` with `.venv/bin/python` in all commands.

**2. Download the dataset.** The dataset is not included in this repository. This command downloads Imagenette (326 MB) from fast.ai and extracts it into `data/`:

```powershell
.venv\Scripts\python scripts\setup_data.py
```

You can also download https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz yourself and extract it so that the folder `data/imagenette2-320/` exists.

**3. Check that everything works** (tests, a 20-image run of the whole pipeline, and the tables and plots rebuilt from the saved results):

```powershell
.venv\Scripts\python -m pytest
.venv\Scripts\python scripts\run_all.py --config configs\smoke.yaml
.venv\Scripts\python scripts\make_report.py
```

**4. Run the full experiments** (several hours on a laptop CPU; finished work is cached, so an interrupted run continues where it stopped):

```powershell
.venv\Scripts\python scripts\run_all.py
.venv\Scripts\python scripts\run_followup.py
.venv\Scripts\python scripts\make_report.py
```

Model weights and ONNX files are not included. The pretrained weights are downloaded by torchvision on the first run, and all ONNX and quantized models are rebuilt by `scripts/run_all.py` and `scripts/run_followup.py` into `models_cache/`. All settings (models, variants, corruption levels, attack strengths, sample sizes, seed) are in `configs/default.yaml`.

## Limitations

- Imagenette's validation images overlap with ImageNet's training images, which the models were trained on. Clean accuracy is therefore too high, but comparisons between variants of the same model are still fair.
- Latency was measured on one laptop CPU that has both performance and efficiency cores. Separate measurement sessions differed by up to about 10%, and results on phones or other hardware may be very different.
- The adversarial attacks were made on the FP32 model and transferred to the quantized models. They are not white-box attacks on the quantized models, so better accuracy under attack does not mean a quantized model is truly more robust.
- 1,000 images and one random seed: differences of 1–2 percentage points are within noise.
- Percentile calibration was added after the first results showed it could help, and it was evaluated on the same images.

## Author

Abdelrahman Sotohy · [GitHub](https://github.com/AbdelrahmanSotohy) · [LinkedIn](https://www.linkedin.com/in/abdelrahman-sotohy-6986b8369/)

## License

MIT, see [LICENSE](LICENSE). The Imagenette dataset (Apache-2.0, images from ImageNet) and the torchvision weights are not part of this repository and keep their own licences.
