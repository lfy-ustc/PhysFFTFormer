# PhysFFTFormer (ICME 2025)

This is the official implementation of paper **"PhysFFTFormer: A Frequency Domain-based Vision Transformer for Efficient Remote Physiological Measurement"**, which is accepted in **ICME 2025**.

---

## 🔍 Abstract

Remote Photoplethysmography (rPPG) is a non-contact technique for extracting physiological signals from facial videos. Recently, Transformer-based architectures have exhibited remarkable performance in rPPG estimation, owing to their excellent long-range spatial-temporal modeling capacities. However, challenges persist in applying Transformer-based rPPG methods, where quadratic computational costs and inadequate feature modeling diversity remain formidable. To address these challenges, we leverage the power of the Frequency Domain-based Vision Transformer and propose an end-to-end model PhysFFTFormer. Specifically, by integrating customized Frequency-Domain Spatiotemporal Self-Attention and Frequency-Domain Discriminative Feed-Forward modules, PhysFFTFormer efficiently captures spatial-temporal dependencies with reduced computational complexity. To extract rich and diverse feature representations, we design a dual-pathway architecture to utilize both raw and differential video frames. Furthermore, the Frequency-Domain Spatiotemporal Cross-Attention module is introduced to enhance information exchange and enable feature complementation between the two pathways. Extensive experiments on multiple benchmark datasets demonstrate PhysFFTFormer's state-of-the-art performance, robustness, and potential for real-world non-contact health monitoring.

---
## 📖 Overview
<p align="center">
  <img src="./figures/model.png" width="80%">
</p>

---

## ✨ Highlights
- 🎯 **Frequency-domain attention modules** for efficient long-range modeling  
- 🧩 **Dual-pathway design** leveraging raw & differential frames  
- 🔗 **Cross-attention mechanism** for complementary feature fusion  
- ⚡ **Lower complexity** than conventional Transformer-based rPPG methods  
- 📊 **State-of-the-art performance** on multiple benchmarks  

---
## ⚖️ Parameters and Computational Efficiency
<p align="center">
  <img src="./figures/analysis.png" width="80%">
</p>

---
## ⚙️ Installation

STEP 1: `bash setup.sh` 

STEP 2: `conda activate rppg-toolbox` 

STEP 3: `pip install -r ./requirements.txt` 

The codes are based on [rPPG-toolbox](https://github.com/ubicomplab/rPPG-Toolbox)

## 📈 Evaluation: Example of Using Pre-trained Models 

Please use config files under `./configs/infer_configs`

For example, if you want to run The model trained on UBFC-rPPG and tested on MMPD, use `python main.py --config_file configs/infer_configs/UBFC-rPPG_PHYSFFTFORMER.yaml`

## 🚀 Training: Example of Training PhysFFTFormer

Please use config files under `./configs/train_configs`

### Intra-dataset on UBFC-rPPG With PhysFFTFormer

STEP 1: Download the UBFC-rPPG raw data via [link](https://sites.google.com/view/ybenezeth/ubfcrppg)

STEP 2: Modify `configs/train_configs/intra/0UBFC-rPPG_PHYSFFTFORMER.yaml` 

STEP 3: Run `python main.py --config_file configs/train_configs/intra/0UBFC-rPPG_PHYSFFTFORMER.yaml` 

### Cross-dataset - Training on UBFC and testing on MPDD With PhysFFTFormer

STEP 1: Download the MPDD raw data by asking the paper authors.

STEP 2: Download the UBFC-rPPG raw data via [link](https://sites.google.com/view/ybenezeth/ubfcrppg)

STEP 3: Modify `configs/train_configs/cross/0UBFC-rPPG_MPDD_PHYSFFTFORMERcross.yaml` 

STEP 4: Run `python main.py --config_file configs/train_configs/cross/0UBFC-rPPG_MPDD_PHYSFFTFORMERcross.yaml` 
## 🙏 Acknowledgements
This repository is built upon the following open-source projects. We sincerely thank the authors for their great work:
- [rPPG-toolbox](https://github.com/ubicomplab/rPPG-Toolbox)
- [RhythmFormer](https://github.com/zizheng-guo/RhythmFormer)

