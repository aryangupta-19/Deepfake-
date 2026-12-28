# T2A: Think Twice before Adaptation: Improving Adaptability of DeepFake Detection via Online Test-Time Adaptation

## Introduction

This repository contains the code for the paper "Think Twice before Adaptation: Improving Adaptability of DeepFake Detection via Online Test-Time Adaptation".

> Deepfake (DF) detectors face significant challenges when deployed in real-world environments, particularly when encountering test samples deviated from training data through either postprocessing manipulations or distribution shifts. We demonstrate postprocessing techniques can completely obscure generation artifacts presented in DF samples, leading to performance degradation of DF detectors. To address these challenges, we propose Think Twice before Adaptation (\texttt{T$^2$A}), a novel online test-time adaptation method that enhances the adaptability of detectors during inference without requiring access to source training data or labels. Our key idea is to enable the model to explore alternative options through an Uncertainty-aware Negative Learning objective rather than solely relying on its initial predictions as commonly seen in entropy minimization (EM)-based approaches. We also introduce an Uncertain Sample Prioritization strategy and Gradients Masking technique to improve the adaptation by focusing on important samples and model parameters. Our theoretical analysis demonstrates that the proposed negative learning objective exhibits complementary behavior to EM, facilitating better adaptation capability. Empirically, our method achieves state-of-the-art results compared to existing test-time adaptation (TTA) approaches and significantly enhances the resilience and generalization of DF detectors during inference.



## Installation

For easy installation, we recommend using the environment provided in [DeepFakeBench](https://github.com/SCLBD/DeepfakeBench).

```bash
git clone https://github.com/SCLBD/DeepfakeBench.git
cd DeepfakeBench
conda create -n DeepfakeBench python=3.7.2
conda activate DeepfakeBench
sh install.sh

```

## Usage

```python
import torch
from adapters import create_adapter
import yaml

config = yaml.safe_load(open("configs/T2A.yaml", "r"))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
your_model = your_model.to(device)

adapter = create_adapter(
    adaptation_method=config["adaptation_method"],
    model=your_model,
    device=device,
    **config["adapter_config"]
)

# Adapt and get predictions
predictions = adapter.adapt_and_predict(data)
```

This repository provides the adaptation adapters, not a detector or dataset. Supply a
detector that accepts the preprocessed `data` dictionary and returns class logits as
`{"cls": logits}`, along with its checkpoint and preprocessing pipeline.

### Smoke test

Run the included synthetic-data test to check that T2A adapts a tiny detector and
returns finite predictions:

```bash
source .venv/bin/activate
python smoke_test.py
```

This checks the adapter integration only; it does not measure deepfake detection
accuracy.

### Local image detector web app

The app uses the official DeepfakeBench Xception checkpoint trained on
FaceForensics++ and aligns the largest detected face before inference. DeepfakeBench
code and checkpoint are licensed CC BY-NC 4.0 (**non-commercial use only**). YuNet
face detection is MIT-licensed. Scores are estimates, not proof of authenticity.

Install the web dependencies and fetch the matching benchmark source/checkpoint:

```bash
source .venv/bin/activate
python -m pip install -r requirements-web.txt
git clone --depth 1 --branch v1.0.1 --filter=blob:none --sparse https://github.com/SCLBD/DeepfakeBench.git .third_party/DeepfakeBench
git -C .third_party/DeepfakeBench sparse-checkout set training/networks training/utils
mkdir -p .models
curl -L --fail -o .models/xception_best.pth https://github.com/SCLBD/DeepfakeBench/releases/download/v1.0.1/xception_best.pth
python app.py
```

Open [http://127.0.0.1:7860](http://127.0.0.1:7860). T2A updates are retained across
uploads, as in online test-time adaptation. Use **Reset adaptation** to restore the
pretrained model weights and optimizer state. The app does not expose a public
network interface. Scores below a 60% maximum are shown as **Uncertain**; this is a
display cutoff, not a calibrated confidence guarantee. Stop it with `Ctrl+C`.

### Evaluate on Celeb-DF and other unseen datasets

The datasets are not included in this repository. Request access from the dataset
owners, follow their terms, and use only their official held-out test split. Celeb-DF
access is requested through the [dataset authors' form](https://forms.gle/2jYBby6y1FBU3u6q9).
Google/Jigsaw DFD and the FaceShifter extension are available through the
[FaceForensics dataset access process](https://github.com/ondyari/FaceForensics).
DFDC Preview data is distributed through the
[Kaggle Deepfake Detection Challenge](https://www.kaggle.com/c/deepfake-detection-challenge/data).
UADFV and the other datasets must be obtained under their own author-provided terms.
The detector checkpoint itself is CC BY-NC 4.0, so this setup is for non-commercial
use unless separate permission is obtained.

For Celeb-DF-v1, point at the extracted root containing
`List_of_testing_videos.txt`, `Celeb-real/`, `YouTube-real/`, and `Celeb-synthesis/`:

```bash
source .venv/bin/activate
python evaluate_unseen_datasets.py /path/to/Celeb-DF-v1 --mode both --frames-per-video 8
```

For the other datasets (or to evaluate several in one run), prepare a CSV manifest
with one row per video and these columns:

```csv
dataset,split,video_path,label
Celeb-DF-v1,test,/data/Celeb-DF-v1/Celeb-real/real_video.mp4,real
Celeb-DF-v2,test,/data/Celeb-DF-v2/Celeb-synthesis/fake_video.mp4,fake
DFD,test,/data/DFD/original/real_video.mp4,real
DFDCP,test,/data/DFDCP/fake/fake_video.mp4,fake
UADFV,test,/data/UADFV/real/real_video.mp4,real
FaceShifter,test,/data/FaceShifter/fake/fake_video.mp4,fake
```

`label` is `real`/`fake` (or `0`/`1`); only rows with `split=test` are evaluated.
Relative video paths are resolved relative to the manifest. Build this manifest from
each dataset's official test list/metadata, not by mixing training videos into the
test set. Here `DFD` means the Google/Jigsaw Deep Fake Detection Dataset, and
`DFDCP` means DFDC Preview. Then run:

```bash
python evaluate_unseen_datasets.py /path/to/unseen_test_manifest.csv \
  --mode both --frames-per-video 8
```

The evaluator compares **source** Xception (BatchNorm running statistics, no updates)
with TTA. It reads all test videos, uniformly samples frames, preprocesses faces, then
shuffles the dataset's frame list with `--seed` before batched inference. TTA resets
once before each dataset and adapts continuously across batches; it does not reset
between videos. The default batch size is 32. It reports frame- and video-level ROC-AUC,
average precision, and accuracy; video scores are the mean of valid frame Fake
probabilities. Frame and video CSVs plus a JSON summary are written separately for
each dataset, mode, and post-processing setting in `unseen-dataset-results/`.

Optional `--postproc` modes (`blur`, `resize`, `contrast`, `saturation`) apply an
image-quality shift before face detection/alignment; `--level 1` through `5` selects
severity. Example:

```bash
python evaluate_unseen_datasets.py /path/to/manifest.csv \
  --mode both --frames-per-video 8 --batch-size 32 --seed 42 \
  --postproc blur --level 3
```

These results follow the configured evaluation protocol and are not an exact
reproduction of published benchmark numbers; sampling, post-processing, batch order,
and adaptation can affect results.

Check for overlap before calling a dataset “unseen”: FaceShifter is distributed as a
FaceForensics extension, and the checkpoint was trained on FaceForensics++; establish
whether those particular videos/manipulations were included in its training data.
Celeb-DF-v1 and v2 should also be reported separately.


