# LipNet: End-to-End Sentence-level Lip Reading

Implementation of **LipNet** (Spatiotemporal Convolutional Neural Networks) for lip reading, trained on the GRID Corpus. This project was engineered to perform character-level video-to-text transcription with high accuracy.

**Metric:** Achieved **<1% Character Error Rate (CER)** on the Validation Set.


## 🧠 Architecture
- **Spatial Feature Extraction:** 3D Convolutional Neural Networks (3D-CNN)
- **Temporal Sequence Modeling:** Bidirectional Gated Recurrent Units (Bi-LSTM)
- **Loss Function:** Connectionist Temporal Classification (CTC) loss for alignment-free learning.

Original implementation developed during Data Analytics Internship (2023). Updated in 2026 for TensorFlow 2.x compatibility.
