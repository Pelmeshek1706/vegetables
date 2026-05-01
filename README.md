# Smart Scale Produce Recognition

Lightweight computer vision baseline for camera-assisted fruit and vegetable suggestions on retail scales.

The idea is simple: when a customer places produce on a scale, the terminal should not force them to search the catalog manually, remember a PLU code, or type a product name. A small camera can capture the item on the scale platform, a classifier can rank the most likely produce classes, and the UI can show the best candidates immediately. This repository is a notebook-first R&D prototype for that workflow.

The experiment was motivated by scale and self-checkout UX observed in Czech supermarkets, where camera-assisted suggestions reduce manual product lookup. This project tests whether the same type of feature can be approximated with a compact edge-friendly classifier.

## What This Repository Contains

- A full PackEat variety-classification experiment over 65 fruit and vegetable variety classes.
- A PyTorch `MobileNetV3-Small` baseline initialized from ImageNet weights.
- A stratified `train / test / val` split with class balance.
- Top-k ranking metrics for retail UI usage, especially `mAP@3`.
- Validation and test reports, per-class quality tables, confusion matrices, and inference examples.
- Disabled export hooks for TorchScript and ONNX, ready to enable after the checkpoint is finalized.

Primary notebook:

```text
output/jupyter-notebook/packeat_variety_full_run_mapak.ipynb
```

Main artifact directory:

```text
output/jupyter-notebook/artifacts/packeat_full_run/
```

## Problem Framing

This is not a generic object detection problem. In a scale terminal, the item is already placed in a known physical region, so a fixed ROI crop plus classification is a practical first baseline. The model should return ranked suggestions, not a single hard decision:

```text
item on scale -> image crop -> resize to 224x224 -> classifier -> top-k product suggestions
```

This is closer to information retrieval than pure top-1 classification. A store can have multiple visually similar variants of the same product, such as several apple or tomato varieties. If the correct SKU is visible in the top 3 suggestions, the UX can still be fast even when top-1 is not perfect.

## Dataset

This experiment uses PackEat, a retail-oriented dataset for packed and unpacked fruits and vegetables.

- Publication: [Packed Fruits and Vegetables Visual Classification and Segmentation Benchmark](https://www.nature.com/articles/s41597-025-06298-6), Scientific Data 12, Article 2045, 2025.
- Dataset DOI used by the notebook: [10.5281/zenodo.16901178](https://doi.org/10.5281/zenodo.16901178).
- Zenodo record linked by the paper: [zenodo.org/records/16901177](https://zenodo.org/records/16901177).
- Kaggle code/baseline page: [Packed Fruits and Vegetables Recognition Benchmark](https://www.kaggle.com/datasets/sergeynesteruk/packed-fruits-and-vegetables-recognition-benchmark/data).

PackEat is useful for this task because it contains retail-like imagery, packed goods in plastic bags, multiple viewpoints, object count annotations, total weight annotations, 34 species, and 65 varieties. The notebook uses `taxonomy.csv` and `variety_classification.csv` to build the label mapping.

The dataset is downloaded by the notebook from Zenodo through the Zenodo API. Do not treat `data/raw/packeat/` as source code; it is generated data and should normally be excluded from Git history unless you intentionally redistribute the dataset under its original terms.

## Method

The baseline is a `torchvision.models.mobilenet_v3_small` classifier:

- Backbone: `MobileNetV3-Small`.
- Weights: `MobileNet_V3_Small_Weights.DEFAULT`.
- Output head: final classifier layer replaced with a 65-class linear head.
- Trainable parameters: `1,584,481`.
- Input size: `224x224` RGB.
- Normalization: ImageNet mean/std.
- Training augmentations: random resized crop, horizontal flip, small rotation, light color jitter.
- Validation/test preprocessing: resize to 256, center crop to 224.

Training configuration from the notebook:

| Setting | Value |
| --- | --- |
| Target level | variety |
| Classes | 65 |
| Split strategy | stratified train/test/val |
| Train fraction | 0.8 |
| Test fraction | 0.1 |
| Validation fraction | 0.1 |
| Batch size | 32 |
| Epochs | 2 |
| Optimizer | AdamW |
| Learning rate | `1e-4` |
| Weight decay | `1e-4` |
| Loss | Cross entropy with label smoothing |
| Label smoothing | `0.05` |
| Scheduler | `CosineAnnealingLR` |
| Target metric | `mAP@3` |
| Seed | 42 |
| Device in recorded run | PyTorch MPS on Apple Silicon |
| AMP | disabled |

Split sizes:

| Split | Rows |
| --- | ---: |
| train | 82,729 |
| test | 10,341 |
| val | 10,342 |

## Why mAP@3

For a retail scale, the product UI should show a ranked shortlist. `mAP@3` is used as the target metric because it rewards the correct class being near the top of the suggestion list.

For this single-label setting:

```text
AP@3 = 1 / rank if the true class is present in top 3, otherwise 0
mAP@3 = mean(AP@3 over all images)
```

This is stricter than a raw top-3 hit rate because a correct class at rank 1 contributes more than a correct class at rank 2 or 3.

## Results

Recorded training output from `packeat_variety_full_run_mapak.ipynb`:

| Epoch | Train loss | Val loss | Val top-1 | Val mAP@3 | Val macro F1 | Epoch time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.2128 | 0.6873 | 0.937 | 0.962 | 0.935 | 1050.4 s |
| 2 | 0.6728 | 0.5949 | 0.968 | 0.981 | 0.968 | 1048.6 s |

Best checkpoint:

```text
output/jupyter-notebook/artifacts/packeat_full_run/checkpoints/packeat_mobilenetv3_small_mapk_best.pt
```

Best validation summary:

| Split | Loss | Top-1 | Top-3 hit | Top-5 hit | mAP@3 | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| validation | 0.5949 | 0.9680 | 0.9957 | 0.9985 | 0.9813 | 0.9676 |
| test | - | 0.9658 | 0.9969 | 0.9988 | 0.9804 | 0.9658 |

The recorded notebook run used Apple Silicon MPS. Each training epoch took about 17.5 minutes. The checkpoint is about 19 MB and can be reduced further for deployment by exporting and quantizing the model.

## Visual Artifacts

PackEat sample preview:

![PackEat train preview](output/jupyter-notebook/artifacts/packeat_full_run/plots/full_train_preview.png)

Validation diagnostics:

![Validation per-class F1](output/jupyter-notebook/artifacts/packeat_full_run/plots/packeat_full_run_val_per_class_f1.png)

![Validation confusion matrix](output/jupyter-notebook/artifacts/packeat_full_run/plots/packeat_full_val_confusion_matrix.png)

## Inference Examples

The inference helper supports random sampling, explicit class lookup, and direct image path inference. It reports preprocessing time, classification time, total time, and top-5 predictions.

| True class | Top-1 prediction | Confidence | Classification time | Total time |
| --- | --- | ---: | ---: | ---: |
| cabbage (cauliflower) | cabbage (cauliflower) | 98.87% | 196.1 ms | 204.0 ms |
| apple (fuji) | apple (fuji) | 99.24% | 8.7 ms | 18.3 ms |
| grapefruit | grapefruit | 86.76% | 7.1 ms | 16.2 ms |

The local demo examples range from about 7 ms to 196 ms for classification on the development machine. Treat these as notebook measurements, not a production SLA. On a real scale terminal, latency must be benchmarked on the target CPU/NPU after quantization.

<p>
  <img src="output/jupyter-notebook/artifacts/packeat_full_run/plots/inference_apple_fuji.png" alt="Inference apple fuji" width="48%">
  <img src="output/jupyter-notebook/artifacts/packeat_full_run/plots/inference_grapefruit.png" alt="Inference grapefruit" width="48%">
</p>

## Class-Level Validation Quality

Full CSV reports are stored under:

```text
output/jupyter-notebook/artifacts/packeat_full_run/manifests/
```

Key files:

- `class_report.csv`: validation per-class precision, recall, F1, support.
- `species_report.csv`: validation species-level report.
- `test_class_report.csv`: test per-class precision, recall, F1, support.
- `test_species_report.csv`: test species-level report.
- `stratified_val_predictions.csv`: validation predictions with top-5 probabilities.
- `test_predictions.csv`: test predictions with top-5 probabilities.

Validation class-level report:

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| apple (fuji) | 0.9886 | 0.8700 | 0.9255 | 100 |
| apple (golden) | 0.9745 | 0.9684 | 0.9714 | 158 |
| apple (granny) | 0.9698 | 0.9956 | 0.9825 | 226 |
| apple (ligol) | 0.9119 | 0.9764 | 0.9431 | 212 |
| apple (red_delicious) | 0.9533 | 0.9577 | 0.9555 | 213 |
| apple (spartan) | 0.9447 | 0.8880 | 0.9155 | 250 |
| apricot (armenian) | 0.9724 | 0.9860 | 0.9792 | 143 |
| apricot (jerdel) | 0.9839 | 0.7439 | 0.8472 | 82 |
| avocado (hass) | 1.0000 | 0.9494 | 0.9741 | 178 |
| avocado (zutano) | 0.9814 | 0.9693 | 0.9753 | 163 |
| banana (mini) | 0.9860 | 0.9658 | 0.9758 | 146 |
| banana (yellow) | 0.9824 | 0.9709 | 0.9766 | 172 |
| beet (round) | 0.9407 | 0.9955 | 0.9673 | 223 |
| cabbage (broccoli) | 0.9608 | 0.9899 | 0.9751 | 99 |
| cabbage (cauliflower) | 0.9948 | 1.0000 | 0.9974 | 191 |
| cabbage (peking) | 0.9673 | 0.9801 | 0.9737 | 151 |
| cabbage (white) | 0.9899 | 0.9949 | 0.9924 | 198 |
| carrot | 0.9956 | 0.9956 | 0.9956 | 227 |
| corn | 1.0000 | 1.0000 | 1.0000 | 159 |
| cucumber (long) | 0.9586 | 0.9929 | 0.9754 | 140 |
| cucumber (medium) | 0.9594 | 0.9692 | 0.9643 | 195 |
| daikon | 0.9700 | 0.9898 | 0.9798 | 98 |
| garlic | 0.9918 | 0.9680 | 0.9798 | 125 |
| grape (black) | 0.9861 | 0.9861 | 0.9861 | 216 |
| grape (green) | 1.0000 | 0.9932 | 0.9966 | 147 |
| grape (pink) | 0.9739 | 0.9803 | 0.9770 | 152 |
| grapefruit | 1.0000 | 0.9250 | 0.9610 | 40 |
| kiwi | 0.9652 | 1.0000 | 0.9823 | 194 |
| lemon (orange) | 0.9755 | 0.9815 | 0.9785 | 162 |
| lemon (yellow) | 0.9764 | 0.9466 | 0.9612 | 131 |
| lime | 0.9861 | 0.9467 | 0.9660 | 150 |
| mango | 0.9880 | 0.9647 | 0.9762 | 85 |
| melon (torpeda) | 0.9804 | 1.0000 | 0.9901 | 100 |
| nectarine (flat) | 0.9010 | 0.9681 | 0.9333 | 188 |
| nectarine (round) | 0.9610 | 0.9120 | 0.9359 | 216 |
| onion (purple) | 0.9581 | 0.9938 | 0.9756 | 161 |
| onion (white) | 0.9932 | 0.9932 | 0.9932 | 147 |
| orange | 0.9256 | 0.9868 | 0.9552 | 227 |
| pear (conference) | 0.9710 | 0.9571 | 0.9640 | 70 |
| pear (williams_rouge) | 0.9742 | 0.9643 | 0.9692 | 196 |
| pepper (chili) | 0.9559 | 1.0000 | 0.9774 | 65 |
| pepper (sweet_elonged) | 0.9573 | 0.9712 | 0.9642 | 208 |
| pepper (sweet_green) | 1.0000 | 0.9795 | 0.9896 | 244 |
| pepper (sweet_red) | 0.9892 | 0.9840 | 0.9866 | 187 |
| pepper (sweet_yellow) | 0.9351 | 0.9719 | 0.9532 | 178 |
| plum (pink) | 0.9779 | 0.9852 | 0.9815 | 135 |
| plum (purple) | 0.9795 | 0.9728 | 0.9761 | 147 |
| pomegranate | 0.9621 | 0.9407 | 0.9513 | 135 |
| pomelo | 0.9461 | 0.9698 | 0.9578 | 199 |
| potato (pink) | 1.0000 | 0.9500 | 0.9744 | 100 |
| potato (yellow) | 0.9510 | 0.9798 | 0.9652 | 99 |
| pumpkin (elonged) | 1.0000 | 0.9694 | 0.9845 | 98 |
| raddish (elonged) | 1.0000 | 0.9375 | 0.9677 | 48 |
| raddish (round) | 0.9779 | 0.9888 | 0.9833 | 179 |
| salad (green) | 0.9817 | 1.0000 | 0.9908 | 215 |
| tangerine | 0.9677 | 0.9231 | 0.9449 | 65 |
| tomato (bull_heart) | 0.9134 | 0.9906 | 0.9505 | 213 |
| tomato (cherry_red) | 0.9760 | 0.9269 | 0.9508 | 219 |
| tomato (cherry_yellow) | 0.9550 | 0.9953 | 0.9747 | 213 |
| tomato (pink) | 0.9716 | 0.9344 | 0.9526 | 183 |
| tomato (slivka) | 0.9171 | 0.9486 | 0.9326 | 175 |
| tomato (yellow) | 0.9657 | 0.9037 | 0.9337 | 187 |
| watermelon (elonged) | 1.0000 | 1.0000 | 1.0000 | 98 |
| zucchini (green) | 0.9704 | 0.9647 | 0.9676 | 170 |
| zucchini (white) | 0.9860 | 0.9338 | 0.9592 | 151 |
| macro avg | 0.9712 | 0.9652 | 0.9676 | 10,342 |
| weighted avg | 0.9686 | 0.9680 | 0.9678 | 10,342 |

Lowest validation F1 classes are mostly visually similar or low-support varieties, such as `apricot (jerdel)`, `apple (spartan)`, `apple (fuji)`, `tomato (slivka)`, and `nectarine (flat)`. That is expected for a retail setup where many classes are close variants of the same species.

## Reproducing the Experiment

Create an environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision pillow numpy pandas scikit-learn matplotlib seaborn requests tqdm jupyter
```

Run the notebook:

```bash
jupyter notebook output/jupyter-notebook/packeat_variety_full_run_mapak.ipynb
```

The notebook will:

1. Download PackEat classification assets from Zenodo.
2. Extract train/test archives under `data/raw/packeat/`.
3. Build a stable 65-class variety label mapping.
4. Create a stratified `train / test / val` split.
5. Train `MobileNetV3-Small`.
6. Save checkpoints, reports, predictions, and plots under `output/jupyter-notebook/artifacts/packeat_full_run/`.

Local environment recorded in the notebook:

- Python: `3.11.9`.
- Core libraries: PyTorch, torchvision, pandas, NumPy, scikit-learn, Pillow, matplotlib, seaborn, requests, tqdm.
- Device selection: CUDA if available, else MPS if available, else CPU.

## Repository Layout

```text
.
|-- README.md
|-- ml-research-tz-smart-scale-produce.md
|-- edge-ml-smart-scales-fruit-vegetable-recognition.en.md
|-- scripts/
|   `-- build_packeat_full_run_notebook.py
|-- output/
|   `-- jupyter-notebook/
|       |-- packeat_variety_full_run_mapak.ipynb
|       `-- artifacts/
|           `-- packeat_full_run/
|               |-- checkpoints/
|               |-- manifests/
|               `-- plots/
`-- data/
    `-- raw/
        `-- packeat/  # generated dataset files, usually not committed
```

## Production Adaptation Notes

This repository is not a production checkout system. It is a baseline for testing whether camera-assisted produce ranking is technically plausible with a small model.

A realistic store pilot should use store-specific data:

1. Select one or two high-traffic stores.
2. Install camera-equipped scales or self-checkout terminals on a limited lane set.
3. Collect images with the exact production camera angle, lighting, scale surface, and packaging conditions.
4. Store the final selected SKU, top-k model suggestions, confidence scores, weight, and timestamp.
5. Fine-tune this baseline on the collected data.
6. A/B test against standard manual lookup.

Useful A/B metrics:

- Time from stable weight or image capture to label print.
- Top-1 and top-3 SKU selection rate.
- Manual search fallback rate.
- Number of product corrections.
- Queue delay at peak hours.
- Per-class error rate for visually similar SKUs.

The model should eventually be combined with non-visual signals:

- Weight plausibility by SKU.
- Store-specific SKU availability.
- Produce category selected in the UI.
- SKU popularity by store and time.
- Confidence thresholds and fallback behavior.

## Deployment Direction

`MobileNetV3-Small` is intentionally compact and suitable for edge experiments. The current notebook keeps training in PyTorch and stores a PyTorch checkpoint. For deployment, the next steps are:

- Export TorchScript or ONNX by enabling `RUN_EXPORT = True`.
- Convert to an edge runtime format such as ONNX Runtime Mobile or TFLite.
- Apply post-training quantization or quantization-aware training.
- Benchmark latency on the actual scale terminal hardware.
- Keep UI behavior top-k based instead of forcing an automatic top-1 label.

The target UX does not require perfect top-1 classification. It requires the correct product to appear in a small, fast, visually clear suggestion list.

## Limitations

- The split is stratified by class, not by store, device, collection date, or lighting condition. Real production generalization can be lower.
- The model was trained on PackEat, not on a specific supermarket chain catalog.
- No weight-based reranking is implemented yet, although scale weight is an obvious production signal.
- Export hooks are present but disabled in the recorded run.
- The notebook stores absolute local paths in some CSV outputs because it was executed locally.
- Dataset licensing and redistribution terms belong to the original PackEat authors and should be checked before publishing derived artifacts.

## Citation

If you use PackEat, cite the original dataset paper:

```text
Illarionova, S., Nesteruk, S., Elina, T. et al.
Packed Fruits and Vegetables Visual Classification and Segmentation Benchmark.
Scientific Data 12, 2045 (2025).
https://doi.org/10.1038/s41597-025-06298-6
```

Dataset DOI:

```text
https://doi.org/10.5281/zenodo.16901178
```
