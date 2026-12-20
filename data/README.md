# Data

The videos, the leaf detection dataset and the detector weights are distributed separately (see the main
README). Place them here:

```
SNAP-Health/
├── data/
│   ├── ground_truth_profiles.csv     ground truth per plant and canopy level (included)
│   ├── videos/                       one stem scan per plant
│   │   └── Plant A.mp4 ... Plant E.mp4
│   └── leaf_detection/               leaf bounding boxes in YOLO format, one class (Leaf)
│       ├── data.yaml
│       └── {train,valid,test}/{images,labels}/
└── weights/
    └── snap_health_leaf_yolo26l.pt
```

`data.yaml` points to the three image folders. Without a `path` entry they are read relative to the file:

```yaml
train: train/images
val: valid/images
test: test/images
nc: 1
names: ['Leaf']
```

## Videos

Record one plant per video. Move from the stem base to the canopy at a steady speed and distance, for about
30 seconds. The pipeline assigns the first third of the video to the Low canopy level, the second to Mid and
the last to High. The plant name is read from the file name (`Plant A - Scan.mp4` becomes `Plant_A`).

## Ground truth

`ground_truth_profiles.csv` holds one row per plant and canopy level, as annotated by expert agronomists:

| Column | Values |
|---|---|
| `plant` | `Plant_A` ... `Plant_E` |
| `level` | `High`, `Mid`, `Low` |
| `health` | `Healthy`, `Not Healthy` |
| `category` | `Nutrient`, `Fungal`, `Bacterial`, `Viral`, `Pest`, `Abiotic`, `Other`, `Uncertain`, `Healthy` |
| `disease` | dominant disease or disorder |
| `severity` | `Low`, `Medium`, `High` (empty for healthy levels) |
| `dangerous` | `yes` if fungal, bacterial or viral symptoms were seen in the level |

## VLM outputs

`results/vlm_outputs/<model>/<plant>.json` holds the raw replies of the eight benchmarked models. Step 4 writes
the same format. Each record has the file name and canopy level of a leaf, the Stage A reply and decision, and
the Stage B reply.
