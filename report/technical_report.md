# Efficiency vs. Robustness: Benchmarking Post-Training Quantization for Edge Deployment

**Abdelrahman Sotohy** · Technical report

## Abstract

Post-training quantization (PTQ) is the cheapest way to shrink a neural network for edge deployment: it needs no retraining and only a few hundred unlabelled images. This report measures what it costs and why it sometimes fails. Four pretrained ImageNet classifiers (MobileNetV3-Small, MobileNetV3-Large, ResNet-18 and EfficientNet-B0) are exported to ONNX and converted to FP16, dynamic INT8 and three static INT8 recipes. They are evaluated with ONNX Runtime on a laptop CPU for accuracy, size, latency, robustness to five image corruptions, and robustness to transferred FGSM and PGD attacks.

On 1,000 Imagenette validation images, static INT8 made ResNet-18 4.0× smaller and 2.6× faster with no loss in accuracy or robustness. The same recipe collapsed MobileNetV3-Small (76.2% → 1.4%) and EfficientNet-B0 (84.8% → 25.4%) and gave no latency benefit on any of the three mobile networks. A follow-up study traces the collapse to two independent causes. The first is per-tensor weight quantization, which per-channel scales fix completely. The second is per-tensor *activation* quantization at the network's stem, where a single outlier channel stretches the 8-bit range until small channels vanish. Quantizing only the first convolution of MobileNetV3-Small reduces it to 1.5%; keeping its two most sensitive layers in FP32 restores 66.7%. Calibration choice matters greatly but no method is best for all models. Quantized models were never more vulnerable to transferred attacks, but a model whose clean accuracy was restored could still be less robust to corruptions.

## 1. Introduction

Models deployed on phones and embedded boards must fit tight budgets for storage, memory and latency. Quantization addresses all three by storing weights, and optionally activations, in fewer bits. Post-training quantization is attractive because it works on an already-trained model without access to the training pipeline.

Efficiency is usually reported together with clean accuracy only. A deployed model also sees blurred, noisy, badly exposed or compressed images, and possibly adversarial inputs. This report asks three questions, and a fourth that arose from the results:

1. How much accuracy, model size and CPU latency are traded when pretrained classifiers are compressed with PTQ?
2. Are quantized models less robust than full-precision models to common corruptions and to adversarial perturbations?
3. Which PTQ method gives the best efficiency–robustness trade-off?
4. Why does static INT8 collapse on some architectures, and how much can be recovered without retraining?

The study is deliberately small: CPU only, no training, 1,000 evaluation images. Every number is produced by the accompanying code and stored as CSV.

## 2. Related work

**Quantization.** Jacob et al. [1] introduced the integer-only inference scheme with affine (scale and zero-point) quantization that most toolchains use. Krishnamoorthi [2] compared post-training and quantization-aware approaches and showed that per-channel weight quantization is important for convolutional networks. Nagel et al. [3] showed that per-tensor PTQ can collapse on MobileNet-style networks because, after batch-norm folding, weight ranges differ greatly between the channels of depthwise convolutions; they proposed cross-layer equalization as a data-free remedy. Sheng et al. [4] traced MobileNetV1's 8-bit accuracy loss to batch normalization and ReLU6 around the depthwise layers. Migacz [21] introduced entropy (KL-divergence) calibration of activation ranges. Surveys by Gholami et al. [5] and Nagel et al. [6] cover the field.

**Robustness to corruptions.** Hendrycks and Dietterich [7] introduced ImageNet-C, a benchmark of common corruptions, and showed that clean accuracy does not predict corruption robustness. The corruptions used here follow that benchmark in spirit.

**Adversarial robustness.** Goodfellow et al. [8] proposed the single-step FGSM attack and Madry et al. [9] the iterative PGD attack. Papernot et al. [10] showed that adversarial examples transfer between models. Lin et al. [11] found that vanilla quantization can amplify adversarial noise, and Bernhard et al. [12] found that adversarial examples transfer poorly between full-precision and quantized models. Athalye et al. [13] warned that defences which merely hide gradients, as rounding does, give a false sense of security. That warning shapes how Section 5.3 is interpreted.

**Models.** MobileNetV3 [14], ResNet [15] and EfficientNet [16], with weights from torchvision.

## 3. Method

### 3.1 Models and data

The four models use torchvision's `IMAGENET1K_V1` weights. Each is wrapped so that mean/standard-deviation normalisation happens inside the model, so every variant takes raw pixels in [0, 1] and perturbation budgets are in pixel units. Evaluation uses Imagenette [17], a 10-class subset of ImageNet [18]. Each class is mapped to its ImageNet index and the models are evaluated as 1000-way classifiers. A fixed random subset of 100 validation images per class (1,000 images, seed 0) is used for all reported numbers, and a disjoint set of 200 training images for calibration. Images are resized to 256 pixels on the shorter side (bilinear) and center-cropped to 224.

### 3.2 Quantization variants

Models are exported to ONNX (opset 17) and converted with ONNX Runtime 1.32:

- **FP32**: the baseline export.
- **FP16**: all tensors in half precision; inputs and outputs stay float32.
- **INT8 dynamic**: 8-bit weights (one scale per tensor); activation ranges are computed at run time for each input.
- **INT8 static** in QDQ format: signed 8-bit weights and unsigned 8-bit activations, with activation ranges fixed by calibration (one scale per activation tensor). Three recipes: **per-tensor** weights with MinMax calibration, **per-channel** weights with MinMax calibration, and per-channel weights with **percentile** (99.999) calibration. The percentile recipe was added after the diagnosis in Section 5.4.

### 3.3 Measurements

**Efficiency.** Top-1 and top-5 accuracy, file size, and agreement (share of images with the same top-1 class as FP32). Latency is measured at batch size 1 with 4 threads: 20 warm-up runs, then the median and 95th percentile of 200 timed runs. Throughput is measured at batch sizes 1 and 32. Each model file is benchmarked in a fresh process, and memory is reported as that process's peak resident memory minus its memory before the model was loaded.

**Corruptions.** Gaussian noise (σ = 0.04, 0.08, 0.16), Gaussian blur (σ = 1, 2, 3 px), brightness (×1.3, ×1.6, ×2.0), contrast reduction (×0.6, ×0.4, ×0.2) and JPEG compression (quality 30, 15, 7), applied to the 224×224 8-bit images. The summary metric is the relative drop, (clean − mean corrupted accuracy) / clean.

**Adversarial transfer.** ONNX Runtime does not provide gradients, and rounding makes the gradients of an INT8 model zero almost everywhere. Adversarial examples are therefore crafted on the FP32 PyTorch model with FGSM and PGD (10 steps of ε/4, random start) at ε = 1/255, 2/255 and 4/255 (L∞). They are rounded to 8-bit images and evaluated unchanged on all variants. This is a transfer attack; it is white-box only for the FP32 model.

**Statistics.** The 95% normal-approximation confidence interval on top-1 is about ±2.0 to ±2.7 points for the working models at n = 1,000.

### 3.4 Follow-up study

To explain the INT8 failures, activation ranges are calibrated once per model and method and reused by every recipe, so recipes differ only in *what* is quantized.

- **Weights vs. activations.** "Weights only" rounds every Conv/Gemm weight to 8 bits and back inside an FP32 model, per tensor or per channel. "Activations only" uses 16-bit weights with 8-bit activations, because ONNX Runtime cannot quantize a convolution's activations without its weights.
- **Calibration methods.** MinMax, entropy and percentile (99.999). ONNX Runtime's `quantize_static` does not expose the entropy calibrator's bin counts; with its defaults (128 bins, 128 quantized bins) the KL threshold search has a single candidate, the full range, and reproduces MinMax byte for byte. The entropy calibrator is therefore called directly with 2,048 bins and 128 quantized bins, as in [21].
- **Per-layer sensitivity.** Exactly one Conv/Gemm layer is quantized (its weights, input and output activation; per-channel weights, MinMax ranges) and the accuracy drop is measured on all 1,000 images. This was done for every one of the 200 layers of the three affected models.
- **Mixed precision.** The k most sensitive layers (k = 1, 2, 4, 8, 16) are kept in FP32 and the rest quantized. In QDQ format a tensor is quantized whenever its producer or any reader is quantized, so each kept layer's producer and readers are excluded too. A check confirms that every kept layer reads and writes unquantized tensors.
- **Activation ranges.** Per-channel ranges of the first convolution's output on the calibration images.

## 4. Experimental setup

All experiments ran on a laptop with a 13th Gen Intel Core i7-13700H (6 performance and 8 efficiency cores, 20 threads), 15.7 GB RAM and Windows 11, without a GPU. Software: Python 3.11.9, PyTorch 2.15.0, torchvision 0.29.2, ONNX 1.23.2 and ONNX Runtime 1.32.0 with the default CPU execution provider. One YAML file defines models, variants, corruptions, budgets, sample sizes and seed. Results were produced in several resumed runs (predictions are cached), and latency stages were run on an otherwise idle machine.

Three checks support correctness:

- **Export.** PyTorch and ONNX FP32 logits differ by at most 9.5e-06, and their top-1 predictions agree on 100% of images in all 28 clean, corrupted and adversarial conditions.
- **Attack budget.** Every adversarial image stays within its budget after 8-bit rounding.
- **Follow-up consistency.** The follow-up's MinMax and percentile models are byte-identical to the main experiment's.

## 5. Results

Full tables for Sections 5.1–5.3 are in Appendix A.

### 5.1 Efficiency

![Accuracy vs. CPU latency](../figures/accuracy_vs_latency.png)

**FP16** halved every file and changed top-1 by at most 0.1 points, with latency within 8% of FP32. **Static INT8 on ResNet-18** was the clear success: 44.6 → 11.3 MB, 13.2 → 5.1 ms (2.6×), 122 → 27 MB of model memory, and 78.2% top-1 against 77.2% for FP32. **On the mobile networks static INT8 brought no speed-up**: it was 22–28% slower than FP32 on MobileNetV3-Large, 52–56% slower on MobileNetV3-Small, and within 3% on EfficientNet-B0. With MinMax calibration, MobileNetV3-Large lost 4.7–6.0 points, MobileNetV3-Small fell to 0.0–1.4% and EfficientNet-B0 to 0.0–25.4%. **Dynamic INT8** was 1.8× (ResNet-18) to 8.4× (MobileNetV3-Small) slower than FP32 and collapsed on the same two models. Per-channel weights were at least as accurate as per-tensor weights on every model, at the same latency.

### 5.2 Robustness to corruptions

![Accuracy drop per corruption](../figures/corruption_drop.png)

For **ResNet-18**, INT8 did not change corruption robustness: the relative drop was 24.6% for FP32 and 24.5–25.1% for all INT8 variants. For **MobileNetV3-Large**, INT8 was more fragile, with a relative drop of 23.5–26.9% against 19.8% for FP32. The difference is concentrated in contrast reduction and blur. Under the strongest contrast reduction FP32 keeps 85.1%, while static INT8 keeps 46.6% (per-tensor), 60.7% (per-channel) and 69.1% (percentile). Percentile calibration restored clean accuracy (86.8%) but not robustness: its mean corrupted accuracy is 66.4% against 69.5% for FP32, with blur at 50.1% vs. 58.3%. Clean accuracy alone is therefore not a sufficient check for a quantized model. FP16 matched FP32 to within 0.3 points on every corruption (mean over severities).

### 5.3 Adversarial robustness under transfer

![Accuracy vs. epsilon](../figures/accuracy_vs_epsilon.png)

The FP32 models are very vulnerable. At ε = 1/255, FGSM leaves 5.7–7.4% accuracy on three models (25.6% on EfficientNet-B0), and PGD leaves 0.0–7.9%. FP16 behaves identically. On **ResNet-18**, the attacks transfer fully to INT8: FGSM leaves 6.5% on FP32 and 7.0–7.6% on INT8. On **MobileNetV3-Large** they transfer less well: under PGD at ε = 1/255 the INT8 variants keep 3.3–11.0% against 0.0% for FP32, and the advantage disappears by ε = 4/255. Percentile-calibrated EfficientNet-B0 keeps 35.9% under PGD at ε = 1/255 against 7.9% for FP32.

The pattern is consistent: the less a quantized model agrees with FP32 on clean images, the less well an attack crafted on FP32 transfers to it. Following [12, 13], this shows imperfect transfer, not robustness.

### 5.4 Why static INT8 collapses

**Weights or activations?** Table 1 isolates each factor.

**Table 1.** Top-1 accuracy (%) with parts of the model quantized and with three calibration methods.

<!-- table:followup_ablation -->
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
<!-- /table:followup_ablation -->

There are two independent causes:

- **Per-tensor weights.** With unquantized activations, per-tensor 8-bit weights alone destroy MobileNetV3-Small (0.1%) and EfficientNet-B0 (0.0%), while per-channel weights cost nothing on any model. This is the failure described in [3, 4], and it also explains why dynamic INT8, which uses per-tensor weights, collapses on exactly these two models.
- **Activations.** With per-channel weights, "activations only" (2.0%, 26.2%) reproduces the full per-channel result (1.4%, 25.4%). Quantizing only the Conv/Gemm layers gives the same result, so the element-wise operations in the squeeze-and-excitation blocks are not responsible.

Calibration changes the outcome by up to 51 points, but in different directions per model. Entropy calibration is best for EfficientNet-B0 (76.2%) but costs ResNet-18 15 points (63.4% vs. 78.2%). Percentile calibration is best for MobileNetV3-Large (86.8%). No method rescues MobileNetV3-Small (at most 10.5%).

**Which layers?** Figure 1 shows the accuracy drop when only one layer is quantized.

![Per-layer sensitivity](../figures/layer_sensitivity.png)

**Figure 1.** Accuracy drop when only one layer is quantized, for every Conv/Gemm layer in network order.

The damage is concentrated at the input of each network:

- **MobileNetV3-Small:** quantizing only the first convolution gives 1.5%, and only the first depthwise convolution 2.7%. The next worst layer costs 9.4 points.
- **EfficientNet-B0:** the first convolution (−13.1 points) and two early depthwise convolutions (−9.3 and −7.4) dominate.
- **MobileNetV3-Large:** no single layer costs more than 2.3 points.
- **All three:** no squeeze-and-excitation or classifier layer costs more than 0.3 points.

**Why those layers?** Table 2 shows the ranges of the first convolution's output.

**Table 2.** First-convolution output on the 200 calibration images.

<!-- table:stem_ranges -->
| Model             | Range (min, max)   | 8-bit step   | Largest channel max   | Median channel max   | Range / median channel   | Live channels below one step   | Dead channels   |
|:------------------|:-------------------|:-------------|:----------------------|:---------------------|:-------------------------|:-------------------------------|:----------------|
| MobileNetV3-Small | -99.0 to 87.1      | 0.730        | 99.0                  | 5.95                 | 31×                      | 4 of 16                        | 0               |
| MobileNetV3-Large | -52.2 to 55.2      | 0.421        | 55.2                  | 9.22                 | 12×                      | 0 of 16                        | 0               |
| ResNet-18         | -5.4 to 5.5        | 0.043        | 5.5                   | 2.90                 | 4×                       | 0 of 56                        | 8               |
| EfficientNet-B0   | -97.6 to 99.0      | 0.771        | 99.0                  | 13.32                | 15×                      | 1 of 32                        | 0               |
<!-- /table:stem_ranges -->

ONNX Runtime quantizes each activation tensor with one scale. In MobileNetV3-Small and EfficientNet-B0, one channel of the stem output reaches 99 while the median channel stays at 6–13. The 8-bit step is therefore 0.73–0.77, and four of MobileNetV3-Small's sixteen channels never exceed a single step. Their information is erased at the first layer, and the first depthwise convolution, which reads the same tensor after its activation function, inherits the problem.

The ratio between the tensor's range and its median channel orders the models exactly by how badly they collapse: 31× and 15× for the two collapsing models, 12× for MobileNetV3-Large (−4.7 points) and 4× for ResNet-18 (no loss). ResNet-18's eight smallest channels are dead (always about zero), so rounding them costs nothing. This is the activation counterpart of the per-channel weight-range problem in [3]. ONNX Runtime's static quantization uses one scale per activation tensor, so the problem must be handled by clipping (percentile or entropy calibration), equalization [3], or by leaving the stem in higher precision.

**How much does mixed precision recover?** Table 3 keeps the most sensitive layers in FP32.

**Table 3.** Mixed precision: the k most sensitive layers kept in FP32, the rest INT8 (per-channel, MinMax). Latency was measured in a separate session; compare it only with the FP32 row of each model.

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

![Mixed precision](../figures/mixed_precision.png)

Keeping the two stem layers of MobileNetV3-Small in FP32 lifts it from 1.4% to 66.7% at 2.8 MB (FP32: 9.7 MB). EfficientNet-B0 needs more layers: 73.2% with 4 kept and 81.2% with 16 (7.3 MB, FP32 20.2 MB). The remaining gap to FP32 (9.5 points for MobileNetV3-Small with two layers kept, 3.6 for EfficientNet-B0 with sixteen) is spread over many layers. Accuracy comes back but speed does not: the mixed MobileNetV3 models are 36–81% slower than FP32, because each FP32 island adds quantize/dequantize conversions. On EfficientNet-B0 they range from 7% faster to 15% slower.

## 6. Discussion

**RQ1: the cost of PTQ depends far more on the architecture than on the method.** ResNet-18 quantized with every recipe, while the depthwise networks lost accuracy or collapsed and gained no speed on this CPU. Smaller numbers did not mean faster inference: INT8 was faster only where ONNX Runtime's integer kernels dominate the runtime (ResNet-18). FP16 gave no speed-up on this x86 CPU, and dynamic quantization was slower on every model.

**RQ2: quantization did not increase vulnerability to transferred attacks, but it can reduce corruption robustness.** The corruption result is the practically relevant one. Under the strongest contrast reduction, static INT8 MobileNetV3-Large fell to 46.6–69.1% while FP32 kept 85.1%, and the gap persisted after percentile calibration restored clean accuracy. A plausible explanation, consistent with Section 5.4, is that activation ranges are fixed on clean calibration images. When inputs shift, the effective resolution of the 8-bit grid changes. This was not tested directly.

**RQ3: static per-channel INT8 is the best trade-off where it works.** On ResNet-18 it gives a 4× smaller, 2.6× faster model with unchanged accuracy, corruption robustness and transfer behaviour. For the depthwise networks on this CPU, FP16 was the only compression without a speed penalty. INT8 there pays off only when storage or memory is the constraint, and then only with a model-specific calibration or mixed-precision choice.

**RQ4: the INT8 collapse has a concrete, local cause.** It is not a vague accumulation of rounding error. Two layers next to one tensor with an outlier channel explain most of the failure of MobileNetV3-Small (keeping them in FP32 recovers 65 of the 75 lost points). This suggests a practical rule: before deploying a PTQ model, check per-tensor activation ranges against per-channel ranges and run a single-layer sensitivity scan. Both are cheap compared with retraining.

## 7. Limitations

- **Overlap with training data.** Imagenette's validation images overlap ImageNet's training data, which the models were trained on, so clean accuracy is optimistic. Comparisons between variants of the same model remain valid.
- **One laptop CPU.** Latency was measured on a single laptop CPU with mixed performance and efficiency cores. Repeated sessions differed by up to about 10%. ARM devices and other runtimes have different INT8 and FP16 kernels and may rank the variants differently.
- **Transfer attacks only.** The adversarial results come from attacks crafted on the FP32 model, not white-box attacks on the quantized models.
- **Small evaluation set.** 1,000 images from 10 classes and a single seed; differences of one or two points are within noise.
- **Calibration chosen after seeing results.** The percentile variant was added because the diagnosis showed it helps, using the same evaluation images, so its clean accuracy is slightly optimistic. Only 200 calibration images and one setting per calibration method were tried.
- **Mixed precision ranked one layer at a time.** Layer interactions were not searched.
- **Corruptions and preprocessing.** The corruptions are simplified relative to ImageNet-C, and bilinear resizing is used for all models (EfficientNet-B0's reference pipeline is bicubic).

## 8. Future work

- **Quantization-aware training (QAT)** [1, 2] for the depthwise networks, to test whether the accuracy and corruption-robustness gaps close when the model learns to work with 8-bit ranges.
- **Fixing the stem without FP32:** cross-layer equalization [3] or bias correction to shrink the outlier channel, and per-layer calibration choices.
- **Other compression methods:** pruning [19] and knowledge distillation [20], alone and combined with quantization.
- **Real edge devices:** repeat latency and memory measurements on ARM boards and phones with their own INT8 and FP16 kernels.
- **White-box attacks on quantized models**, for example with straight-through gradient estimates, to measure their true adversarial robustness.
- **Larger evaluation:** the full ImageNet validation set and ImageNet-C, several seeds, and calibration on corrupted images.

## References

[1] B. Jacob, S. Kligys, B. Chen, M. Zhu, M. Tang, A. Howard, H. Adam, D. Kalenichenko. "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference." CVPR, 2018.

[2] R. Krishnamoorthi. "Quantizing Deep Convolutional Networks for Efficient Inference: A Whitepaper." arXiv:1806.08342, 2018.

[3] M. Nagel, M. van Baalen, T. Blankevoort, M. Welling. "Data-Free Quantization Through Weight Equalization and Bias Correction." ICCV, 2019.

[4] T. Sheng, C. Feng, S. Zhuo, X. Zhang, L. Shen, M. Aleksic. "A Quantization-Friendly Separable Convolution for MobileNets." arXiv:1803.08607, 2018.

[5] A. Gholami, S. Kim, Z. Dong, Z. Yao, M. W. Mahoney, K. Keutzer. "A Survey of Quantization Methods for Efficient Neural Network Inference." arXiv:2103.13630, 2021.

[6] M. Nagel, M. Fournarakis, R. A. Amjad, Y. Bondarenko, M. van Baalen, T. Blankevoort. "A White Paper on Neural Network Quantization." arXiv:2106.08295, 2021.

[7] D. Hendrycks, T. Dietterich. "Benchmarking Neural Network Robustness to Common Corruptions and Perturbations." ICLR, 2019.

[8] I. J. Goodfellow, J. Shlens, C. Szegedy. "Explaining and Harnessing Adversarial Examples." ICLR, 2015.

[9] A. Madry, A. Makelov, L. Schmidt, D. Tsipras, A. Vladu. "Towards Deep Learning Models Resistant to Adversarial Attacks." ICLR, 2018.

[10] N. Papernot, P. McDaniel, I. Goodfellow. "Transferability in Machine Learning: from Phenomena to Black-Box Attacks using Adversarial Samples." arXiv:1605.07277, 2016.

[11] J. Lin, C. Gan, S. Han. "Defensive Quantization: When Efficiency Meets Robustness." ICLR, 2019.

[12] R. Bernhard, P.-A. Moellic, J.-M. Dutertre. "Impact of Low-Bitwidth Quantization on the Adversarial Robustness for Embedded Neural Networks." arXiv:1909.12741, 2019.

[13] A. Athalye, N. Carlini, D. Wagner. "Obfuscated Gradients Give a False Sense of Security: Circumventing Defenses to Adversarial Examples." ICML, 2018.

[14] A. Howard, M. Sandler, G. Chu, L.-C. Chen, B. Chen, M. Tan, W. Wang, Y. Zhu, R. Pang, V. Vasudevan, Q. V. Le, H. Adam. "Searching for MobileNetV3." ICCV, 2019.

[15] K. He, X. Zhang, S. Ren, J. Sun. "Deep Residual Learning for Image Recognition." CVPR, 2016.

[16] M. Tan, Q. V. Le. "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks." ICML, 2019.

[17] J. Howard. "Imagenette." https://github.com/fastai/imagenette

[18] J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, L. Fei-Fei. "ImageNet: A Large-Scale Hierarchical Image Database." CVPR, 2009.

[19] S. Han, H. Mao, W. J. Dally. "Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding." ICLR, 2016.

[20] G. Hinton, O. Vinyals, J. Dean. "Distilling the Knowledge in a Neural Network." arXiv:1503.02531, 2015.

[21] S. Migacz. "8-bit Inference with TensorRT." NVIDIA GPU Technology Conference (GTC), 2017.

## Appendix A: full result tables

**Table A1.** Efficiency. Top-1 with the half-width of its 95% confidence interval.

<!-- table:efficiency -->
| Model             | Variant                               | Size (MB)   | Top-1 (%)   | Top-5 (%)   | Agree w/ FP32 (%)   | Latency median (ms)   | Latency p95 (ms)   | Throughput b=1 (img/s)   | Throughput b=32 (img/s)   | Model memory (MB)   |
|:------------------|:--------------------------------------|:------------|:------------|:------------|:--------------------|:----------------------|:-------------------|:-------------------------|:--------------------------|:--------------------|
| MobileNetV3-Small | FP32                                  | 9.7         | 76.2 ± 2.6  | 94.4        | 100.0               | 1.66                  | 1.77               | 602                      | 1126                      | 23                  |
| MobileNetV3-Small | FP16                                  | 4.9         | 76.2 ± 2.6  | 94.4        | 99.5                | 1.54                  | 1.78               | 649                      | 1154                      | 26                  |
| MobileNetV3-Small | INT8 dynamic                          | 2.6         | 0.4 ± 0.4   | 3.3         | 0.6                 | 13.99                 | 14.80              | 71                       | 81                        | 23                  |
| MobileNetV3-Small | INT8 static (per-tensor)              | 2.6         | 0.0 ± 0.0   | 0.0         | 0.0                 | 2.58                  | 2.92               | 387                      | 637                       | 23                  |
| MobileNetV3-Small | INT8 static (per-channel)             | 2.8         | 1.4 ± 0.7   | 4.5         | 1.8                 | 2.59                  | 2.99               | 386                      | 638                       | 23                  |
| MobileNetV3-Small | INT8 static (per-channel, percentile) | 2.8         | 2.6 ± 1.0   | 8.1         | 2.9                 | 2.52                  | 2.76               | 396                      | 648                       | 23                  |
| MobileNetV3-Large | FP32                                  | 20.9        | 86.7 ± 2.1  | 98.9        | 100.0               | 3.53                  | 3.79               | 283                      | 382                       | 45                  |
| MobileNetV3-Large | FP16                                  | 10.5        | 86.8 ± 2.1  | 98.9        | 99.9                | 3.46                  | 3.82               | 289                      | 381                       | 46                  |
| MobileNetV3-Large | INT8 dynamic                          | 5.5         | 88.1 ± 2.0  | 99.1        | 89.7                | 27.40                 | 28.93              | 36                       | 39                        | 36                  |
| MobileNetV3-Large | INT8 static (per-tensor)              | 5.5         | 80.7 ± 2.5  | 97.1        | 83.8                | 4.31                  | 4.99               | 232                      | 324                       | 23                  |
| MobileNetV3-Large | INT8 static (per-channel)             | 5.7         | 82.0 ± 2.4  | 98.0        | 86.9                | 4.40                  | 4.79               | 227                      | 326                       | 23                  |
| MobileNetV3-Large | INT8 static (per-channel, percentile) | 5.7         | 86.8 ± 2.1  | 98.5        | 92.9                | 4.52                  | 5.43               | 221                      | 329                       | 23                  |
| ResNet-18         | FP32                                  | 44.6        | 77.2 ± 2.6  | 95.1        | 100.0               | 13.22                 | 13.72              | 76                       | 79                        | 122                 |
| ResNet-18         | FP16                                  | 22.3        | 77.2 ± 2.6  | 95.0        | 100.0               | 13.32                 | 14.19              | 75                       | 78                        | 124                 |
| ResNet-18         | INT8 dynamic                          | 11.2        | 77.4 ± 2.6  | 94.6        | 97.1                | 23.39                 | 24.04              | 43                       | 43                        | 33                  |
| ResNet-18         | INT8 static (per-tensor)              | 11.2        | 77.3 ± 2.6  | 94.4        | 95.5                | 5.09                  | 6.14               | 197                      | 231                       | 27                  |
| ResNet-18         | INT8 static (per-channel)             | 11.3        | 78.2 ± 2.6  | 94.9        | 97.1                | 5.10                  | 5.73               | 196                      | 230                       | 27                  |
| ResNet-18         | INT8 static (per-channel, percentile) | 11.3        | 78.5 ± 2.5  | 95.0        | 97.1                | 5.03                  | 5.35               | 199                      | 231                       | 27                  |
| EfficientNet-B0   | FP32                                  | 20.2        | 84.8 ± 2.2  | 98.9        | 100.0               | 7.24                  | 7.70               | 138                      | 150                       | 53                  |
| EfficientNet-B0   | FP16                                  | 10.2        | 84.7 ± 2.2  | 98.8        | 99.9                | 7.24                  | 7.64               | 138                      | 149                       | 55                  |
| EfficientNet-B0   | INT8 dynamic                          | 5.4         | 0.0 ± 0.0   | 0.0         | 0.0                 | 49.27                 | 50.55              | 20                       | 21                        | 39                  |
| EfficientNet-B0   | INT8 static (per-tensor)              | 5.5         | 0.0 ± 0.0   | 0.3         | 0.0                 | 7.01                  | 7.59               | 143                      | 208                       | 27                  |
| EfficientNet-B0   | INT8 static (per-channel)             | 5.9         | 25.4 ± 2.7  | 48.6        | 26.9                | 7.01                  | 7.67               | 143                      | 208                       | 28                  |
| EfficientNet-B0   | INT8 static (per-channel, percentile) | 5.9         | 68.7 ± 2.9  | 94.1        | 77.0                | 7.11                  | 7.47               | 141                      | 210                       | 26                  |
<!-- /table:efficiency -->

**Table A2.** Corruption robustness: top-1 (%) averaged over three severities.

<!-- table:corruption -->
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
<!-- /table:corruption -->

**Table A3.** Transfer attacks crafted on the FP32 PyTorch model: top-1 (%), 1,000 images.

<!-- table:adversarial -->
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
<!-- /table:adversarial -->
