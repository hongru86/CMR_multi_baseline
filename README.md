# Universal Multi-Sequence, Multi-Center and Multi-View CMR Segmentation Challenge
With cardiovascular diseases (CVDs) remaining the leading global health threat, Cardiac Magnetic Resonance (CMR) imaging stands as the "gold standard" for diagnosis. Consequently, the accuracy and robustness of automated CMR analysis are paramount. While traditional CMR challenges have largely focused on single-sequence, single-slice, or isolated segmentation tasks, these limitations often hinder the generalizability of AI models in complex clinical scenarios.
To bridge this gap, the CMR-Multi Benchmark Challenge is jointly launched by top-tier international institutions, including the Beijing Academy of Artificial Intelligence (BAAI), Beijing Anzhen Hospital, Jinan University, the University of Auckland, and the University of Sydney. As a large-scale, multi-center challenge, it unifies 4D Cine (3D+t) and Late Gadolinium Enhancement (LGE) sequences for the first time. Covering full views of the Short Axis (SAX), 2-Chamber (2CH), and 4-Chamber (4CH), the dataset provides expert-level, precise annotations for ventricles, myocardium, atria, and pathological scars. This initiative aims to provide foundational data support for Cardiac Digital Twins and large-scale medical models, fostering the development of clinically interpretable and cross-platform通用 AI technologies.
## 🎯 Challenge Theme: From Structural Segmentation to Functional Quantification
Hosted in conjunction with the 27th International Conference on Medical Image Computing and Computer Assisted Intervention (MICCAI 2026) and the 1st Workshop on Medical World Models (MWM4MICCAI), this challenge focuses on the following core tasks:
### Task 1: Cine Multi-sequence Segmentation & Wall Motion Abnormality Analysis
Automatic Segmentation: Utilize multi-sequence Cine data to achieve automatic segmentation of the Left/Right Ventricle (LV/RV), Myocardium (MYO), and Left/Right Atrium (LA/RA).
Functional Assessment: Evaluate regional myocardial motion through 4D sequences to quantify cardiac function, specifically the Left Ventricular Ejection Fraction (LVEF).
### Task 2: LGE Multi-sequence Scar Segmentation & Quantitative Analysis
Pathological Segmentation: Perform segmentation of myocardial scars and atrial wall structures within LGE sequences.
Quantitative Metrics: Precisely quantify scar volume, transmurality, and regional distribution, strictly adhering to clinical diagnostic standards for myocardial infarction and cardiomyopathy.

## Data Access 
https://huggingface.co/datasets/TaipingQu/CMR-MULTI
