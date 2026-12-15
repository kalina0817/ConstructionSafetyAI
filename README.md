
# Construction Safety AI

### Context-Aware Vision Reasoning for Proactive Construction Safety

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C?logo=pytorch)
![YOLO11](https://img.shields.io/badge/YOLO11-Object_Detection-purple)
![RT-DETR](https://img.shields.io/badge/RT--DETR-Transformer-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Application-FF4B4B?logo=streamlit)
![Ollama](https://img.shields.io/badge/Ollama-Vision_Language_Models-black)

**Author:** Kalkidan Debassu  
**Degree:** Master of Science in Computer Science  
**University:** University of the District of Columbia  
**Research Advisor:** Dr. Justin Kim  
**Project Duration:** August – December 2026  
**Project Type:** Master's Capstone | Applied Artificial Intelligence

## Project Overview

Construction Safety AI is a context-aware artificial intelligence system developed to support proactive construction-site safety screening through computer vision, scene graph reasoning, and multimodal AI.

Conventional object detection systems identify individual objects but provide limited information about the relationships between workers, protective equipment, tools, and machinery.

This project extends object detection by incorporating spatial relationships, contextual reasoning, worker-level protective equipment assessments, and evidence-based safety alerts into an interactive application.

The system is designed as a research prototype and decision-support tool rather than an autonomous safety enforcement system.

## Project Objectives

- Detect construction workers, personal protective equipment, tools, and heavy machinery.
- Compare deep learning object detection architectures.
- Construct scene graphs representing relationships between detected objects.
- Apply rule-based and vision-language reasoning.
- Identify potential PPE concerns and worker-machinery interactions.
- Generate interpretable safety alerts and structured reports.
- Evaluate detection performance, reasoning behavior, and computational efficiency.

## System Architecture

```mermaid
flowchart TD
    A[Construction Site Image] --> B[Detection Model Selection]
    B --> C[YOLO11n]
    B --> D[RT-DETR-L]

    C --> E[PPE, Vehicles and Toolset-35 Predictions]
    D --> E

    E --> F[Semantic Mapping and Duplicate Filtering]
    F --> G[Scene Graph Construction]

    G --> H[Rule-Based Safety Reasoning]
    G --> I[Optional Vision-Language Reasoning]

    I --> J[MiniCPM-V]
    I --> K[Qwen3-VL]

    H --> L[Evidence-Based Safety Screening]
    J --> L
    K --> L

    L --> M[Automatic Safety Alerts]
    M --> N[Visual Reports and GraphML Export]
    N --> O[Human Review]
```

## Datasets

The final system uses three specialized construction-related datasets.

| Dataset | Purpose |
|---|---|
| PPE | Worker and personal protective equipment detection |
| Vehicles Strict19 | Construction vehicles and heavy machinery detection |
| Toolset-35 | Detection of 35 classes of construction tools and equipment |

Dataset preparation included annotation validation, duplicate analysis, class-label inspection, and dataset quality assessment.

Training, validation, and test partitions are maintained separately to reduce data leakage and support reproducible evaluation.

## AI Models

### Object Detection

| Model | Architecture | Purpose |
|---|---|---|
| YOLO11n | Lightweight convolutional object detector | Efficient image screening, particularly on CPU |
| RT-DETR-L | Transformer-based object detector | Alternative detection model for accuracy and performance comparison |

Each detection architecture uses separate trained checkpoints for PPE, Vehicles, and Toolset-35.

### Contextual Reasoning

| Method | Purpose |
|---|---|
| Scene Graph Rules | Deterministic, image-grounded relationship and safety analysis |
| MiniCPM-V | Multimodal visual reasoning and evidence assessment |
| Qwen3-VL | Multimodal visual reasoning and contextual interpretation |

The rule-based approach operates independently of the vision-language models. Optional visual reasoning provides additional assessment without automatically suppressing existing rule-based alerts.

## Key Features

- Multi-detector computer vision pipeline
- Configurable detection and reasoning models
- Cross-detector semantic mapping and duplicate filtering
- Scene graph generation
- Worker-level protective equipment assessment
- Automatic PPE alerts
- Potential worker-machinery interaction screening
- Visual evidence and explainable findings
- Detection and reasoning model comparisons
- Persistent screening reports
- Interactive GraphML visualization and export

## Model Evaluation

### Object Detection Performance

The following validation results are recorded in the published model comparison report. Accuracy metrics were evaluated using a Google Colab Tesla T4 GPU.

| Dataset | Model | Precision | Recall | mAP@50 | mAP@50–95 |
|---|---|---:|---:|---:|---:|
| PPE | YOLO11n | 70.24% | 70.47% | 74.52% | 54.31% |
| PPE | RT-DETR-L | 74.55% | 76.30% | 79.14% | 60.12% |
| Vehicles | YOLO11n | 93.74% | 86.60% | 92.96% | 77.54% |
| Vehicles | RT-DETR-L | 93.99% | 90.64% | 94.87% | 83.20% |
| Toolset-35 | YOLO11n | 56.38% | 44.85% | 44.68% | 31.40% |
| Toolset-35 | RT-DETR-L | 68.69% | 34.68% | 34.70% | 26.00% |

### Local CPU Inference Performance

CPU benchmarks used 30 sampled test images per model and dataset at an image size of 640 pixels.

| Dataset | YOLO11n | RT-DETR-L | YOLO11n Speedup |
|---|---:|---:|---:|
| PPE | 128.65 ms | 1,152.44 ms | 8.96× |
| Vehicles | 112.37 ms | 1,110.88 ms | 9.89× |
| Toolset-35 | 147.56 ms | 1,119.51 ms | 7.59× |

### Detection Model Selection

YOLO11n is recommended for default CPU-based image screening because of its substantially lower inference latency.

RT-DETR-L achieved higher validation mAP and recall on PPE and Vehicles, making it an accuracy-oriented alternative when additional computation is acceptable.

YOLO11n achieved higher recall and mAP on Toolset-35 while maintaining faster inference.

Full results: [Detector Model Comparison](reports/model_benchmark/combined_model_comparison.json)

### Reasoning Model Evaluation

MiniCPM-V and Qwen3-VL were evaluated against independent human annotations in a limited pilot study.

| Reasoning Model | Evaluation Category | Evaluated Labels | Coverage | Coverage-Adjusted Accuracy |
|---|---|---:|---:|---:|
| MiniCPM-V | Potential missing PPE | 4 | 100% | 50% |
| Qwen3-VL | Potential missing PPE | 4 | 25% | 0% |
| MiniCPM-V | Worker-machinery interaction | 3 | 0% | 0% |
| Qwen3-VL | Worker-machinery interaction | 3 | 0% | 0% |

The results illustrate the limitations of vision-language reasoning on the small evaluated sample and support retaining deterministic safety rules.

These findings should not be interpreted as general-purpose model accuracy estimates.

Full results: [Reasoning Model Evaluation](reports/reasoning_model_comparison/)

### Integration Testing

All four detection and vision-language model combinations completed documented integration testing on November 20, 2026.

| Detection Model | Reasoning Model | Result |
|---|---|---|
| YOLO11n | MiniCPM-V | Passed |
| YOLO11n | Qwen3-VL | Passed |
| RT-DETR-L | MiniCPM-V | Passed |
| RT-DETR-L | Qwen3-VL | Passed |

The documented automated test suite also recorded 145 passed tests and 2 passed subtests.

Integration testing establishes software compatibility and behavior, not overall safety assessment accuracy.

## Application Interface

The Streamlit application includes six main pages:

- **Project Overview:** Research background and project objectives.
- **What the App Checks:** Supported safety screening capabilities.
- **Check a Photo:** Upload an image, select models, and run safety screening.
- **Saved Reports:** Review previous screening results and associated evidence.
- **How We Test:** Research methodology and evaluation workflow.
- **Compare Results:** Review model performance and computational trade-offs.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python 3.11 |
| Deep Learning | PyTorch, Ultralytics |
| Computer Vision | YOLO11n, RT-DETR-L, OpenCV |
| Multimodal AI | MiniCPM-V, Qwen3-VL, Ollama |
| Graph Representation | NetworkX, GraphML |
| Data Processing | NumPy, Pillow, PyYAML |
| Visualization | Matplotlib, Streamlit |
| Testing | unittest, pytest |
| Version Control | Git, GitHub |

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/kalina0817/ConstructionSafetyAI.git
cd ConstructionSafetyAI
```

### 2. Create a Python Virtual Environment

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install torch==2.14.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

### 4. Configure Trained Model Checkpoints

The application expects the following local YOLO11n checkpoints:

```text
runs/detect/runs/detect/ppe_yolo11n_postcorrection_15ep/weights/best.pt

models/toolset35_final_model/toolset35_yolo11n_best.pt

runs/detect/runs/detect/vehicle_yolo11n_corrected_dataset_5ep/weights/best.pt
```

RT-DETR-L checkpoints:

```text
models/rtdetr_l_comparison/ConstructionSafetyAI_model_comparison/
├── rtdetr_l_ppe_best.pt
├── rtdetr_l_toolset35_best.pt
└── rtdetr_l_vehicles_best.pt
```

The datasets and trained model weights are local research artifacts and are not automatically downloaded with the repository.

See [unified_inference.py](unified_inference.py) for model path configuration.

### 5. Configure Vision-Language Models (Optional)

Install Ollama if multimodal visual reasoning is required.

Download the supported models:

```bash
ollama pull minicpm-v:latest
ollama pull qwen3-vl:4b-instruct
```

Ollama is not required when using scene-graph rules alone.

### 6. Launch the Application

From the repository root:

```bash
streamlit run app.py
```

Open the application at:

http://localhost:8501

## Running Image Screening

1. Open the **Check a Photo** page.
2. Upload a construction-site image.
3. Select YOLO11n or RT-DETR-L.
4. Select a reasoning method.
5. Click **Run Screening**.
6. Review detected objects, safety alerts, and visual evidence.
7. Access previous results through **Saved Reports**.

Command-line inference is also supported:

```bash
python unified_inference.py --image path/to/image.jpg --conf 0.25 --imgsz 640
```

## GraphML and Report Generation

The system saves screening results under:

```text
reports/screening_runs_v2/
```

Generated graph files include:

- `detector/detections.graphml`
- `screening_report.graphml`
- `visual_reasoning.graphml` when visual reasoning is used.

The GraphML files provide structured representations of detected objects, contextual relationships, and screening findings.

On Windows, use `Open GraphML.cmd` to open a saved graph file in the included viewer workflow.

## Repository Structure

```text
ConstructionSafetyAI/
├── app.py
├── integrated_app.py
├── unified_inference.py
├── reasoning_engine.py
├── vision_language_reasoning.py
├── screening_assessment.py
├── screening_run.py
├── screening_report_graph.py
├── inference_graph.py
├── model_comparison_page.py
├── reports_page.py
├── evaluate_detector_baselines.py
├── run_screening_pilot.py
├── requirements.txt
├── Open GraphML.cmd
├── capstone/
├── Scripts/
├── research/
├── reports/
├── tests/
├── docs/
└── README.md
```

## Reproducibility and Testing

Run the fixed-detector pilot comparison:

```bash
python run_screening_pilot.py
```

Run detector validation:

```bash
python evaluate_detector_baselines.py --model ppe --split val
python evaluate_detector_baselines.py --model toolset --split val
python evaluate_detector_baselines.py --model vehicles --split val
```

Run automated regression tests:

```bash
python -m unittest discover -s tests -v
```

The held-out test split is locked by default and should only be accessed after model selection and threshold tuning are complete.

Additional research documentation and saved evaluation results are available in the `research/` and `reports/` directories.

## Research and Engineering Contributions

- Designed an end-to-end construction safety AI pipeline spanning detection, reasoning, assessment, and reporting.
- Integrated and compared convolutional and transformer-based object detectors.
- Implemented semantic object association, duplicate filtering, and scene graph representation.
- Integrated deterministic safety rules with multimodal vision-language models.
- Developed worker-level PPE assessments and evidence-based safety alerts.
- Benchmarked detection accuracy and CPU inference performance.
- Developed an interactive application with persistent reports and GraphML visualization.

## Limitations

- Detection performance varies with image quality, lighting, viewing angle, and occlusion.
- Image-space proximity does not establish actual physical distance.
- Missing detections do not necessarily establish missing protective equipment.
- Vision-language models may produce incorrect, conflicting, or inconclusive assessments.
- The pilot reasoning evaluation is limited in scope.
- The system requires further independent validation before operational deployment.

Construction Safety AI is an academic decision-support prototype, not a safety-certification system or a replacement for qualified construction safety professionals.

## Future Work

- Expand independently annotated construction safety evaluation datasets.
- Improve detection of small and partially occluded objects.
- Improve worker-machinery relationship assessment.
- Evaluate additional multimodal reasoning architectures.
- Explore video-based monitoring and temporal reasoning.
- Investigate GPU acceleration and deployment optimization.

## Project Author

**Kalkidan Debassu**  
AI Engineer | M.S. in Computer Science  
University of the District of Columbia

GitHub: [kalina0817](https://github.com/kalina0817)

Developed as a master's capstone project from August to December 2026.
