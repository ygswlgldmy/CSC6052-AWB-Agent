# Which feedback helps a vision-language agent tune white balance?

CSC6052 · Track A · Table 1 replay

Does refreshing the photo or the numerical color summary help an agent tune a shared white balance correction? On 654 LEVI photos, refreshing both reduced mean recovery angular error from **4.050°** with frozen observations to **1.564°**. Refreshing only the numerical summary reached **1.555°**. Every condition still included a photo.

## Reproduce the main table on CPU

Use Python 3.10.12 in a clean environment. With a local copy of [LEVI from the RL-AWB authors](https://github.com/BrianChen1120/RL-AWB/tree/main/dataset), run

```bash
python -m pip install -r requirements.txt
python replay.py /path/to/LEVI
```

To download the authors' public Google Drive folder and run the same evaluation, use a new destination directory

```bash
python replay.py --download ./LEVI
```

Allow about 12 GB for the data. If Google Drive limits downloads or the files arrive in archives, [download LEVI manually](https://drive.google.com/drive/folders/1VeqcIhkr83gL_ZF5DMnvFsmXyC4QhSro), extract the files and run the local command. The dataset directory must contain `img/1.png` through `img/700.png`, matching files in `msk/` and `gt.mat`.

## Reading the output

Each run uses 30 unlabeled Sony images over 30 rounds. The base model refreshes both inputs. The four adapted runs refresh neither input (`none`), only the photo (`image`), only the numerical summary (`text`) or both (`both`). A frozen input keeps its round-one value.

* **Mean and median** are recomputed in degrees. The script reconstructs the shared correction from the eight direction counts per round, applies it to native-resolution Gray-World estimates and scores the results against LEVI illuminants. Lower is better.
* **Changed** sums the recorded number of decisions per round that differ from the same photo's first vote. The aggregate histograms alone cannot identify which photos switched.
* **Seconds** reports measured calibration time on one RTX 3090, excluding data preparation and model loading. CPU replay does not remeasure GPU time.

`table1.json` fixes the split by exclusion. From IDs 1–700, remove the 30 Sony calibration IDs and 16 reserved iPhone IDs. This leaves 300 Sony and 354 iPhone images. Each round stores counts for A through H followed by the changed count. The script starts at zero, halves the step on a direction reversal and clips the two parameters to the stored bounds. It scores update 30 in every run.

## Model provenance

The original runs used [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) at revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, PyTorch 2.8.0 with CUDA 12.8, Transformers 5.5.2, bfloat16 and greedy decisions. The adapted runs used a rank-8 LoRA checkpoint at step 768, SHA-256 `cf6ae51e5462a7cb4b4865b4f27a62e976f5f824e126d550612022ddaa8c35f1`.

This release replays aggregate decisions for Table 1. It does not regenerate model votes or distribute weights, individual decisions or dataset files.
