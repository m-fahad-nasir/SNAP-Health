<h1 align="center">
  🍅 SNAP-Health
</h1>

<h3 align="center">
  Video-Based Tomato Plant Disease Analysis Using<br>
  Optical Flow Guided Sampling and Vision-Language Models
</h3>

<div align="center">
  <a href="https://scholar.google.com/citations?user=g9gcbl0AAAAJ&hl=en&oi=ao">Muhammad Fahad Nasir</a> &nbsp;•&nbsp;
  <a href="https://scholar.google.com/citations?hl=en&user=fZkn9poAAAAJ">Mobeen Ur Rehman</a> &nbsp;•&nbsp;
  <a href="https://scholar.google.com/citations?hl=en&user=fZkn9poAAAAJ">Muhammad Shafay</a> &nbsp;•&nbsp;
  <a href="https://scholar.google.com/citations?user=bCC3kdUAAAAJ&hl=en">Yusra Abdulrahman</a> &nbsp;•&nbsp;
</div>

<p align="center">
  <sub>Khalifa University of Science and Technology &nbsp;·&nbsp; United Arab Emirates University</sub>
</p>

<h4 align="center">
  <!-- replace # with the paper URL -->
  <a href="#"><b>Paper</b></a> &nbsp;•&nbsp;
  <a href="#-dataset-and-weights"><b>Dataset & Weights</b></a> &nbsp;•&nbsp;
  <a href="#-quick-start"><b>Quick Start</b></a> &nbsp;•&nbsp;
  <a href="#-citation"><b>Citation</b></a>
</h4>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python 3.11">
  <img src="https://img.shields.io/badge/Detector-YOLO26-111F68" alt="YOLO26">
  <img src="https://img.shields.io/badge/VLMs-GPT%20%C2%B7%20Claude%20%C2%B7%20Gemini-6E40C9" alt="VLMs">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="MIT License"></a>
</p>

<div align="center">

<img height="65" alt="Khalifa University" src="https://github.com/user-attachments/assets/f9af6b5d-b8f3-4ca9-9398-d1d01cea6262" />&nbsp;&nbsp;

</div>

---

## 📌 Overview

**SNAP-Health** (Smart and Fast AI-based Scouting Plant Health) turns a 30-second smartphone scan of a tomato
stem into a plant-level health assessment. Instead of photographing leaves one by one, the grower films the
plant from the stem base to the canopy. The pipeline finds the leaves, keeps a small set of sharp and distinct
ones, and has a Vision-Language Model (VLM) assess them.

- **Video to leaves**: YOLO26 leaf detection, Laplacian sharpness scoring and DBSCAN clustering reduce 4,150
  leaf detections from five plants to about 30 representative leaves per plant (96.3 % fewer images).
- **Two-stage VLM analysis**: a low-cost quality gate rejects unusable crops, then a stronger model assesses
  health, disease, severity and visible symptoms.
- **Plant health score and report**: leaf findings are combined per canopy level into a score from 0 to 100
  and a written scouting report.
- **VLM benchmark**: eight commercial models from OpenAI, Anthropic and Google, compared with expert agronomist
  annotations on plant, canopy and disease-risk level.

<p align="center">
  <img src="assets/demo_plants.gif" width="90%" alt="SNAP-Health results for Plants A to E">
  <br>
  <sub><b>Plants A to E.</b> Agronomist assessment (left) and SNAP-Health analysis with GPT-4.1 (right).</sub>
</p>

---

## 🧠 Framework

<p align="center">
  <img src="assets/fig_framework.jpg" width="100%" alt="SNAP-Health framework">
</p>

**1. Leaf extraction.** The video is sampled at 2 FPS. The first, second and last third of the scan correspond
to the Low, Mid and High canopy levels. Leaves are detected in every sampled frame, scored by the variance of
the Laplacian, and the three largest per frame are cropped.

<p align="center">
  <img src="assets/fig_detection.jpg" width="80%" alt="Leaf detection on Plant A">
  <br>
  <sub><b>Leaf detection.</b> Top-3 leaves in bright colours, blurry leaves in grey, other leaves in red.</sub>
</p>

**2. Representative selection.** Crops are embedded with MobileNetV3 and clustered with DBSCAN in each canopy
level. The sharpest crop of each cluster represents it, with at most ten leaves per level.

<p align="center">
  <img src="assets/fig_clusters.png" width="90%" alt="Leaf embedding clusters of Plant A">
  <br>
  <sub><b>Plant A.</b> Each dot is a leaf crop; ringed dots are the representatives sent to the VLM.</sub>
</p>

**3. Two-stage VLM analysis.** Stage A (GPT-4o) checks that the leaf is visible, unobstructed and fills the
image. Stage B returns health status, disease, severity and reasoning. Both prompts are in
[`configs/prompts`](configs/prompts).

**4. Plant health score and report.** Each canopy level gets the majority profile of its leaves. The score
subtracts a penalty that depends on disease category and severity, weighted towards new growth:

| | |
|:--|:--|
| Plant score | 100 − Σ w · penalty(category, severity), &nbsp; with w = 0.5 High, 0.3 Mid, 0.2 Low |
| Full plant agreement | L1 = 100 − 2 · \|score − ground truth score\| |
| Layer trend agreement | L2 = 30 health + 25 category + 15 disease + 15 severity + 15 dangerous disease |
| Disease/risk handling | L3 = 0.55 · category accuracy + 0.45 · dangerous-disease accuracy |
| Overall score | 0.40 L1 + 0.35 L2 + 0.25 L3 − 0.15 · false-gate rate |

All coefficients are in [`snap_health/scoring.py`](snap_health/scoring.py). An LLM then writes the scouting
report from the score and the leaf findings; it does not change the score.

---

## 🌱 Dataset and Weights

<!-- replace # with the Google Drive links -->
<p align="center">
  <a href="#"><img src="https://img.shields.io/badge/Dataset-Google%20Drive-4285F4?logo=googledrive&logoColor=white&style=for-the-badge" alt="Download the dataset"></a>
  &nbsp;
  <a href="#"><img src="https://img.shields.io/badge/Weights-Google%20Drive-34A853?logo=googledrive&logoColor=white&style=for-the-badge" alt="Download the weights"></a>
</p>

| | |
|:--|:--|
| **Videos** | 5 tomato plants, one 27 to 35 s stem-to-canopy scan each, commercial greenhouse, UAE |
| **Ground truth** | health, disease category, disease and severity per plant and canopy level (expert agronomists) |
| **Leaf detection set** | 307 images with 4,760 leaf boxes; 230 / 46 / 31 train / validation / test |
| **Detector weights** | YOLO26-L, one class (Leaf) |

<p align="center">
  <img src="assets/fig_data.jpg" width="85%" alt="Data acquisition and annotation">
</p>

| Plant | Duration (s) | Frames (2 FPS) | Leaf detections | Representatives |
|:--|:-:|:-:|:-:|:-:|
| A | 35 | 71 | 1,422 | 30 |
| B | 27 | 54 | 302 | 30 |
| C | 30 | 62 | 926 | 30 |
| D | 27 | 55 | 662 | 30 |
| E | 31 | 63 | 838 | 34 |

Place the files as described in [`data/README.md`](data/README.md).

---

## 📊 Results

<div align="center">

| Model | Overall | Full plant | Layer trend | Disease / risk | Health | Category | Severity | Dangerous disease |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| **GPT-4.1** | **69.1** | **87.2** | **61.6** | 55.0 | **86.7** | 40.0 | **80.0** | **73.3** |
| GPT-5.2 | 66.5 | 84.2 | 60.3 | 51.3 | **86.7** | 33.3 | **80.0** | **73.3** |
| Gemini Flash Lite 2.5 | 66.5 | 78.6 | 59.7 | **62.3** | 80.0 | **53.3** | 66.7 | **73.3** |
| Gemini Flash Lite 3.1 | 65.1 | **87.2** | 57.3 | 45.3 | **86.7** | 33.3 | 73.3 | 60.0 |
| Gemini Flash 2.5 | 57.6 | 79.0 | 53.8 | 34.0 | **86.7** | 40.0 | **80.0** | 26.7 |
| Claude Sonnet 4.6 | 44.8 | 70.4 | 40.0 | 15.7 | 80.0 | 6.7 | **80.0** | 26.7 |
| Claude Haiku 4.5 | 34.9 | 48.6 | 28.5 | 27.0 | 53.3 | 0.0 | 53.3 | 60.0 |
| Claude Sonnet 4.0 | 33.7 | 48.8 | 34.9 | 12.7 | 73.3 | 6.7 | 66.7 | 20.0 |

</div>

<sub>Scores and accuracies in %, over 15 canopy levels of five plants. Category and disease of a canopy level are
the most frequent labels among its unhealthy leaves, also when most of its leaves are healthy. Run step 5 with
<code>--healthy-category</code> to count such levels as Healthy instead.</sub>

<p align="center">
  <img src="assets/fig_score_difference.png" width="49%" alt="Plant score difference per model">
  <img src="assets/fig_model_agreement.png" width="49%" alt="Agreement between models">
  <br>
  <sub><b>Left:</b> VLM plant score minus ground truth. <b>Right:</b> share of leaves with the same disease label.</sub>
</p>

---

## ⚙️ Installation

```bash
git clone https://github.com/m-fahad-nasir/SNAP-Health.git
cd SNAP-Health
conda env create -f environment.yml
conda activate snap-health
```

With pip only: `pip install -r requirements.txt` (Python 3.10 or newer). To run the detector on a GPU, first
install the PyTorch build that matches your CUDA version
([pytorch.org](https://pytorch.org/get-started/locally/)).

**API keys** are needed only for VLM inference and the written report: copy `.env.example` to `.env` and add
your keys. `.env` is git-ignored.

---

## 🚀 Quick Start

Reproduce the results table and both figures above from the published VLM outputs. No dataset, GPU or API keys
are needed.

```bash
python scripts/05_evaluate.py
```

---

## 🔁 Full Pipeline

| Step | Script | Output |
|:-:|:--|:--|
| 1 | `01_train_detector.py` (optional) | leaf detector weights and validation metrics |
| 2 | `02_extract_leaves.py` | Top-3 leaf crops per frame in `outputs/leaves/` |
| 3 | `03_select_representatives.py` | representative leaves and cluster maps in `outputs/representatives/` |
| 4 | `04_run_vlm.py` | Stage A and Stage B replies in `outputs/vlm/` |
| 5 | `05_evaluate.py` | plant scores, model ranking and figures in `outputs/evaluation/` |
| 6 | `06_generate_report.py` | plant health reports in `outputs/reports/` |
| | `optical_flow.py` | camera and stem motion per frame pair in `outputs/optical_flow/` |

All scripts are in [`scripts/`](scripts) and document their options with `--help`.

```bash
# 2-3. video to representative leaves
python scripts/02_extract_leaves.py --videos data/videos --weights weights/snap_health_leaf_yolo26l.pt
python scripts/03_select_representatives.py

# 4. VLM analysis with one model (leave out --models for all eight; runs resume automatically)
python scripts/04_run_vlm.py --models gpt-4.1

# 5. benchmark against the ground truth
python scripts/05_evaluate.py --predictions outputs/vlm

# 6. plant health reports
python scripts/06_generate_report.py --predictions outputs/vlm/gpt-4.1

# camera motion with optical flow, at 2 FPS by default
python scripts/optical_flow.py --videos data/videos --fps 2 --save-frames
```

For plants without ground truth, skip step 5. Useful options: `--fps` and `--top-k` (step 2), `--per-level`,
`--eps` and `--min-sharpness` (step 3).

<details>
<summary><b>Repository structure</b></summary>

```
SNAP-Health/
├── snap_health/                Python package
│   ├── video.py                frame sampling and canopy levels
│   ├── detection.py            leaf detection, sharpness and overlays
│   ├── representatives.py      embeddings, DBSCAN and representative selection
│   ├── optical_flow.py         camera and stem motion
│   ├── vlm.py                  API clients and the two-stage analysis
│   └── scoring.py              leaf parsing, plant score and evaluation
├── scripts/                    pipeline steps
├── configs/                    models.yaml, yolo.yaml, prompts/
├── data/                       ground truth profiles and dataset layout
├── results/vlm_outputs/        raw replies of the eight benchmarked models
└── tests/                      unit tests (pytest)
```

Run the unit tests with `pytest`.

</details>

---

## 📝 Citation

If you use the code or the dataset, please cite:

```bibtex
@article{nasir2026snaphealth,
  title   = {{SNAP-Health}: Video-Based Tomato Plant Disease Analysis Using Optical Flow Guided
             Sampling and Vision-Language Models},
  author  = {Nasir, Muhammad Fahad and Rehman, Mobeen Ur and Shafay, Muhammad and Abdulrahman, Yusra},
  journal = {TBD},
  year    = {2026},
  doi     = {}
}
```

## 📄 License

The code is released under the [MIT License](LICENSE). The dataset is distributed under its own license. The leaf
detector uses [Ultralytics](https://github.com/ultralytics/ultralytics), which is licensed under AGPL-3.0.

## 🙏 Acknowledgment

This research was funded by Khalifa University of Science and Technology through the
Silal: Mobile application strawberry disease inspection project (KU-EXT-8475000026-2025).
