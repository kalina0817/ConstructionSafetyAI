
# Construction Safety AI

> **Clean master's capstone workspace:** [capstone/](capstone/README.md).
> New independent research application, methods, reproducibility scripts, and
> tests live there. The existing workspace is preserved while the clean
> project is verified.

Construction Safety AI is a research prototype for screening construction-site
images with PPE, toolset, and vehicle object detectors. It combines independent
model predictions, prepares them for human review, and can generate cautious
worker-level recommendations from findings that a reviewer confirms.

This software is **not** a safety-certification system, regulatory assessment,
or substitute for a qualified safety professional. A detector prediction,
bounding-box overlap, or image-space distance is not proof of a violation,
physical distance, or hazard.

## Current project state

- Raw datasets are stored under `data/raw/`; prepared datasets are under
  `data/processed/`.
- Dataset audits and preparation utilities are in the project root and
  `Scripts/`.
- Training run directories under `runs/detect/` contain model checkpoints,
  arguments, and validation logs.
- The written baseline report at
  `data/reports/ConstructionSafetyAI_Dataset_Training_Evaluation_Report.docx`
  records held-out test metrics, including per-class results for all three
  detectors.
- `unified_inference.py` runs the three selected checkpoints on one image and
  writes its report and annotated image under `reports/inference_runs/`.
- `integrated_app.py` provides image upload, inference, human review, and the
  adjudication-to-recommendation workflow.

Baseline detector training and held-out test evaluation have been completed
and reported. Reproducing those results from code is still incomplete: there
is no checked-in training/evaluation entry point or machine-readable final
test report. The integrated review and recommendation workflow also needs its
own independent evaluation; detector metrics alone do not validate it.

The written report records these held-out baselines:

| Detector | Test images | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|---:|
| PPE | 141 | 0.654 | 0.676 | 0.681 | 0.507 |
| Toolset | 527 | 0.478 | 0.409 | 0.405 | 0.248 |
| Vehicles | 2,669 | 0.930 | 0.841 | 0.921 | 0.765 |

These are values transcribed from the report, not rerun as part of the current
code changes. The report also shows substantially weaker results for several
missing-PPE and toolset classes.

## Environment setup

Use Python 3.11 and a virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.14.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

The trained checkpoints are expected at:

- `runs/detect/runs/detect/ppe_yolo11n_postcorrection_15ep/weights/best.pt`
- `runs/detect/runs/detect/toolset_yolo11n_continuation_final5-2/weights/best.pt`
- `runs/detect/runs/detect/vehicle_yolo11n_continuation_5ep/weights/best.pt`

Those model files are local artifacts; the dependency file does not download
them.

## Run the application

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Open **Check a photo**, upload one site photo, choose a detection model and
a reasoning method, and click **Run Screening**. The selected family loads
its trained PPE, Toolset-35, and Vehicles checkpoints. Alerts appear automatically
with photo evidence and five gear checks per detected worker. The report opens
with bar charts of safety alerts and protective gear checks. Open **Saved reports** to review earlier checks.
To view a saved GraphML file directly, double-click it in File Explorer after
the viewer is registered, or run `Open GraphML.cmd` and choose the file.

Scene-graph rules run locally without Ollama. MiniCPM-V and Qwen3-VL use the
installed Ollama models `minicpm-v:latest` and `qwen3-vl:4b-instruct`. The app
preserves rule-based alerts if a visual check is incomplete. Each new run under
`reports/screening_runs_v2` saves `detector/detections.graphml` and
`screening_report.graphml`. Runs that use a visual model also save
`visual_reasoning.graphml`. Command-line inference saves `detections.graphml`
in its output run folder. To convert an additional folder of archived runs,
run `python migrate_inference_reports.py path/to/reports`.

Run the fixed-detector comparison on the original 12 pilot photos:

```powershell
python run_screening_pilot.py
```

Each comparison is saved in a new folder under `reports/screening_pilots_v2`.

For command-line inference:

```powershell
python unified_inference.py --image path\to\image.jpg --conf 0.25 --imgsz 640
```

Reproduce detector validation metrics and preserve checkpoint and dataset
hashes:

```powershell
python evaluate_detector_baselines.py --model ppe --split val
python evaluate_detector_baselines.py --model toolset --split val
python evaluate_detector_baselines.py --model vehicles --split val
```

Validation is the default. The `test` split is locked and requires
`--allow-locked-test`; use that flag only for the preregistered final
evaluation after model selection and threshold tuning are complete. Evaluation
records are saved under `reports/detector_evaluations/`.

To run an individual report stage, specify the exact inference directory:

```powershell
python build_adjudicated_report.py --run-folder reports\inference_runs\<run-id>
python associate_worker_findings.py --run-folder reports\inference_runs\<run-id>
python safety_reasoning.py --run-folder reports\inference_runs\<run-id>
```

The Streamlit app passes the selected run directory to each stage
automatically. Explicit run selection prevents scripts from silently using a
stale report.

## Dataset validation

Validate the corrected PPE dataset's label pairs, class IDs, normalized box
coordinates, and image bounds:

```powershell
python validate_annotations.py
```

Validation errors return a nonzero exit code. Keep backup and review files
outside dataset split folders so dataset tools only see active annotations.

## Automated checks

Run the CPU-only pipeline regression tests:

```powershell
python -m unittest discover -s tests -v
```

## Research work required before thesis evaluation

1. Reproduce the reported baseline training and test evaluation from a
   documented command, recording hyperparameters, seeds, software versions,
   checkpoint provenance, and per-class metrics.
2. Keep the existing held-out test sets locked; do not tune thresholds or
   models against them. Use a separate scenario-based set to assess the
   integrated workflow.
3. Measure human-review agreement and document reviewer instructions,
   adjudication, false positives, and false negatives. The latest 40-image
   duplicate report has 5 manually reviewed images and 35 still awaiting
   review.
4. Investigate false positives and weaker classes reported in the baseline,
   especially missing-PPE classes, toolset gloves/safety glasses, and
   machinery predictions that create spurious spatial candidates.
5. Treat spatial relationships as image-space metadata only; do not present
   them as physical proximity or risk estimates without calibrated evidence
   and domain validation.

## Person duplicate review

The fixed 40-image duplicate-filter audit has a separate reviewer interface:

```powershell
streamlit run review_person_duplicates.py
```

The interface shows each source image and a person-only overlay, distinguishes
retained from suppressed person boxes, records the visible-person count and
per-suppression judgments, and saves annotations to
`reports/person_duplicate_validation_final_40_reviews.json`. Existing
manually reviewed images are excluded from the initial queue. The original
CSV, Markdown report, inference outputs, dataset labels, and splits are not
modified. This is a descriptive audit set; do not use it to tune thresholds
or train models.

## Capstone research status

The research workspace distinguishes implemented software from demonstrated
research findings. See
[`research/plan_to_implementation.md`](research/plan_to_implementation.md)
for the status of each proposal research question, experiment gate, dataset
integrity commitment, and advisor decision. No integrated-system accuracy or
ablation result is claimed until an independently labeled scenario set exists.

### Detection and reasoning model compatibility

Verified on November 20, 2026, using the same test image:

| Detection model | Reasoning model | Status |
|---|---|---|
| YOLO11n | Qwen3-VL | Passed |
| YOLO11n | MiniCPM-V | Passed |
| RT-DETR-L | Qwen3-VL | Passed |
| RT-DETR-L | MiniCPM-V | Passed |

All four runs completed with one reasoning conflict, one inconclusive
finding, zero unassessed findings, and automatic alerts preserved.

The full automated test suite passed: 145 passed, 2 subtests passed.

This verifies integration behavior, not detection accuracy, hazard
classification accuracy, or generalization across unseen scenarios.

# Construction Safety AI

### Context-Aware Vision Reasoning for Proactive Construction Safety

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange?logo=pytorch)
![YOLO](https://img.shields.io/badge/YOLO11-Object%20Detection-purple)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20Application-red?logo=streamlit)
![Project](https://img.shields.io/badge/Project-Master's%20Capstone-green)

**Author:** Kalkidan Debassu  
**University:** University of the District of Columbia  
**Degree:** Master of Science in Computer Science  
**Duration:** August – December 2026  

## Project Overview

Construction Safety AI is an artificial intelligence system that combines computer vision, object detection, scene graphs, and contextual reasoning to identify potential safety concerns in construction-site images.

Traditional object detection systems identify individual objects but may not understand the relationships between workers, protective equipment, tools, and machinery. This project addresses that limitation through contextual reasoning and evidence-based safety screening.

## Key Features

- Construction worker and PPE detection
- Construction machinery and tool detection
- Multi-model inference pipeline
- Scene graph generation
- Spatial relationship extraction
- Context-aware hazard screening
- Explainable safety findings
- Interactive Streamlit application
- Model evaluation and comparison
- Human review and verification

## System Architecture

```mermaid
flowchart TD
    A[Construction Site Image] --> B[Object Detection Models]
    B --> C[Object Classification and Association]
    C --> D[Scene Graph Generation]
    D --> E[Contextual and Spatial Reasoning]
    E --> F[Hazard Screening]
    F --> G[Explanations and Recommendations]
    G --> H[Interactive Dashboard]
    H --> I[Human Review]
```

## Models and Datasets

| Detector | Architecture | Purpose |
|---|---|---|
| PPE | YOLO11n | Worker and protective equipment detection |
| Vehicles | YOLO11n | Construction machinery detection |
| Toolset | YOLO11n | Construction tools and equipment detection |
| Toolset-35 | YOLO11n | Extended 35-class toolset detection |

Toolset-35 is an optional detector configuration in the public implementation.

## Technology Stack

- **Programming Language:** Python
- **Deep Learning:** PyTorch
- **Object Detection:** Ultralytics YOLO11
- **Image Processing:** Pillow, NumPy
- **Contextual Reasoning:** Scene graphs and rule-based reasoning
- **Application Interface:** Streamlit
- **Data Configuration:** YAML and JSON
- **Version Control:** Git and GitHub
- **Testing:** Python unittest

## Model Evaluation

The following results represent the previously documented held-out detector baselines.

| Detector | Test Images | Precision | Recall | mAP@50 | mAP@50–95 |
|---|---:|---:|---:|---:|---:|
| PPE | 141 | 65.4% | 67.6% | 68.1% | 50.7% |
| Toolset | 527 | 47.8% | 40.9% | 40.5% | 24.8% |
| Vehicles | 2,669 | 93.0% | 84.1% | 92.1% | 76.5% |

These results describe individual object detectors, not the accuracy of the complete contextual reasoning system. The Toolset results refer to the original baseline rather than Toolset-35.

## Application

The Streamlit application contains three primary workspaces:

### Research Overview

Provides the project background, objectives, methodology, and research context.

### Image Screening

Allows users to analyze construction-site images, visualize detected objects, and examine potential safety concerns and contextual relationships.

### Scenario Evaluation

Supports the evaluation of contextual reasoning results against independently annotated construction safety scenarios.

## Repository Structure

```text
ConstructionSafetyAI/
├── capstone/
│   ├── app.py
│   ├── requirements.txt
│   ├── construction_safety/
│   │   ├── config.py
│   │   ├── inference.py
│   │   ├── pipeline.py
│   │   ├── reasoning.py
│   │   ├── association.py
│   │   ├── hazard_screening.py
│   │   ├── explanations.py
│   │   ├── recommendations.py
│   │   └── evaluation.py
│   ├── pages/
│   ├── research/
│   ├── scripts/
│   └── tests/
├── reports/
├── research/
├── Scripts/
├── tests/
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/kalina0817/ConstructionSafetyAI.git
cd ConstructionSafetyAI/capstone
```

### 2. Create a virtual environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Configure model weights

Provide the authorized trained model checkpoints and datasets at the locations specified in:

`capstone/construction_safety/config.py`

The trained weights and datasets are local artifacts and are not automatically downloaded.

### 5. Run the application

```bash
streamlit run app.py
```

Open the application at:

http://localhost:8501

## Testing

Run the automated regression tests from the capstone directory:

```bash
python -m unittest discover -s tests -v
```

## Research and Engineering Contributions

- Developed a multi-detector computer vision pipeline for construction safety screening.
- Implemented scene graph construction and contextual relationship extraction.
- Developed rule-based reasoning for potential construction safety concerns.
- Integrated explainable findings and recommendations into an interactive application.
- Implemented dataset auditing, model evaluation, and reproducibility tools.
- Connected object-level predictions with scene-level safety analysis.

## Limitations

- Detection performance depends on training data quality, lighting, viewing angles, and occlusion.
- Image-space proximity does not establish real-world physical distance.
- Detector predictions require human verification.
- The system is a research prototype and is not a substitute for professional construction safety inspections.

## Future Work

- Expand comparative evaluation of object detection architectures.
- Explore vision-language models for contextual understanding.
- Evaluate reasoning performance using independently annotated safety scenarios.
- Improve recognition of complex and ambiguous construction activities.
- Extend the system to real-time video analysis.

## About the Author

**Kalkidan Debassu**

AI Engineer | M.S. Computer Science | Teaching Assistant

My interests include artificial intelligence, machine learning, deep learning, computer vision, explainable AI, and intelligent systems.

**GitHub:** https://github.com/kalina0817



Developed as a Master's Capstone Project at the University of the District of Columbia, August–December 2026.

