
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

---

Developed as a Master's Capstone Project at the University of the District of Columbia, August–December 2026.
