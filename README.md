# Which feedback helps a vision-language agent tune white balance?

CSC6052 · Track A · Table 1

Does refreshing the photo or the numerical color summary help an agent tune a shared white balance correction? On 654 LEVI photos, refreshing both reduced mean recovery angular error from **4.050°** with frozen observations to **1.564°**. Refreshing only the numerical summary reached **1.555°**. Every condition still included a photo.

Two paths reproduce the same table. **CPU replay** starts from archived round counts. **GPU calibration** starts from 30 unlabeled Sony photos, generates new decisions with Qwen and the included LoRA adapter, then scores them on CPU. Both use the same 654 native-resolution evaluation photos.

## Set up the data and CPU environment

Run the commands from the repository root on Linux with Python 3.10.12. The two environments use different NumPy versions. Work directories live outside the checkout to keep downloads and local traces out of Git.

```bash
export WORK="$HOME/awb-reproduction"
export LEVI="/path/to/LEVI"
mkdir -p "$WORK"
python3.10 -m venv "$WORK/cpu"
"$WORK/cpu/bin/python" -m pip install -r requirements.txt
```

Set `LEVI` to your extracted [LEVI dataset](https://github.com/BrianChen1120/RL-AWB/tree/main/dataset). To download it and run CPU replay together, use a new destination directory

```bash
export LEVI="$WORK/LEVI"
"$WORK/cpu/bin/python" replay.py --download "$LEVI"
```

Allow about 12 GB for the data. If Google Drive limits downloads or the files arrive in archives, [download LEVI manually](https://drive.google.com/drive/folders/1VeqcIhkr83gL_ZF5DMnvFsmXyC4QhSro), extract the files and run the local command. The dataset directory must contain `img/1.png` through `img/700.png`, matching files in `msk/` and `gt.mat`.

## CPU replay with local data

```bash
"$WORK/cpu/bin/python" replay.py "$LEVI"
```

## GPU calibration from photos

We used one NVIDIA RTX 3090 (24 GB) with CUDA 12.8. Set `LEVI` to the directory directly containing `img/` and `msk/`. Download the pinned base model once. The repository includes the small adapter.

```bash
python3.10 -m venv "$WORK/gpu"
"$WORK/gpu/bin/python" -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
"$WORK/gpu/bin/python" -m pip install -r gpu.txt
"$WORK/gpu/bin/hf" download Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --local-dir "$WORK/model"
```

The following commands prepare the inputs, run all five conditions and score the new votes. Use a new preview directory on first preparation. You can reuse the resulting previews across runs.

```bash
"$WORK/cpu/bin/python" prepare.py "$LEVI" "$WORK/previews"
HF_HUB_OFFLINE=1 "$WORK/gpu/bin/python" calibrate.py "$WORK/previews" "$WORK/fresh" --model "$WORK/model"
"$WORK/cpu/bin/python" replay.py "$LEVI" --fresh "$WORK/fresh"
```

For a shorter check, append `--arms both` to the last two commands. To finish the other four conditions later, append `--arms none image text base` to the calibration command and then score all five without `--arms`. Each completed run writes one local JSON file. Existing runs are protected from overwrite. For a new experiment choose a new output directory.

Only the 30 calibration previews are reduced to 384 × 256. The preparation step copies the ordered calibration IDs and controller settings into `previews/config.json`. Inference reads this directory, the checkpoint and the base model. It has no dependency on archived votes or ground truth. Each round uses three batches of ten. The model selects one of eight letters per image. The controller interprets these as perturbation directions and subtracts the mean direction in log illuminant space. The original gain wording in the prompt can disagree with the implemented adjustment. We preserve it for reproducibility.

With `--fresh`, the evaluator checks image order, votes, step sizes and parameter updates for every round. Missing traces cause an error. The evaluator never fills missing rows with archived results. Both paths use the original 3000 × 2000 Sony and 2016 × 1512 iPhone evaluation images.

## Reading the output

Each run uses 30 unlabeled Sony images over 30 rounds. The base model refreshes both inputs. The four adapted runs refresh neither input (`none`), only the photo (`image`), only the numerical summary (`text`) or both (`both`). A frozen input keeps its round-one value.

* **Mean and median** are recomputed in degrees. The script reconstructs the shared correction from the eight direction counts per round, applies it to native-resolution Gray-World estimates and scores the results against LEVI illuminants. Lower is better.
* **Changed** counts decisions that differ from each photo's first vote. CPU replay sums the archived changed counts. Fresh evaluation computes these counts from individual votes.
* **Seconds** reports elapsed calibration time, excluding data preparation and model loading. CPU replay shows the original RTX 3090 times. Fresh evaluation shows the time on your GPU.

The original main table gives the following reference values. GPU software and hardware can affect greedy choices near ties.

| Condition | Changed / 900 | Mean (°) | Median (°) | Seconds |
|:--|--:|--:|--:|--:|
| base | 0 | 4.398 | 4.265 | 113.4 |
| none | 0 | 4.050 | 3.907 | 113.6 |
| image | 4 | 4.054 | 3.913 | 114.2 |
| text | 424 | 1.555 | 1.230 | 111.9 |
| both | 406 | 1.564 | 1.233 | 116.6 |

`table1.json` fixes the split by exclusion. From IDs 1–700, remove the 30 Sony calibration IDs and 16 reserved iPhone IDs. This leaves 300 Sony and 354 iPhone images. Each round stores counts for A through H followed by the changed count. The script starts at zero, halves the step on a direction reversal and clips the two parameters to the stored bounds. It scores update 30 in every run.

## Model provenance

The original runs used [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) at revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, PyTorch 2.8.0 with CUDA 12.8, Transformers 5.5.2, bfloat16 and greedy decisions. The adapted runs used a rank-8 LoRA checkpoint at step 768, SHA-256 `cf6ae51e5462a7cb4b4865b4f27a62e976f5f824e126d550612022ddaa8c35f1`.

The adapter was trained separately on synthetic perturbations of [CHROMA-MILL](https://arxiv.org/abs/2611.04092) white-light images. The base condition sets the adapter contribution to zero. The release covers calibration and evaluation for Table 1 starting from the frozen checkpoint. Adapter training, the original individual votes, dataset files and Qwen base weights are outside this release.
