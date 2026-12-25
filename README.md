# Dynamic mask Stitching-guided Region Consistency for Semi-supervised 3D Medical Image Segmentation
by Jiahui Wang, Mingfeng Jiang*, Dongsheng Ruan, Yang Li, Tao Tan
## Introduction
This repository is for our paper '[Dynamic mask Stitching-guided Region Consistency for Semi-supervised 3D Medical Image Segmentation]
## Requirements
This repository is based on Pytorch 1.9.1, CUDA11.1 and Python 3.6.5
## Usage

### Dataset
We use [the dataset of 2018 Atrial Segmentation Challenge](http://atriaseg2018.cardiacatlas.org/).
We use [the dataset of Pancreas-CT](https://drive.google.com/file/d/1qzFUtkHx-46kFvHE7RAMhjAdo6dmn4iT/view?usp=sharing/).
### Preprocess
If you want to process .nrrd data into .h5 data, you can use `code/dataloaders/preprocess.py`.
### Pretrained_pth
https://pan.quark.cn/s/1a5981ee72ea


## Acknowledgements
Our code is origin from [UAMT](https://github.com/yulequan/UA-MT), [SASSNet](https://github.com/kleinzcy/SASSnet), [DTC](https://github.com/HiLab-git/DTC), and [MC-Net+](https://github.com/ycwu1997/MC-Net),and [CC-Net+](https://github.com/Cuthbert-Huang/CC-Net) Thanks to these authors for their excellent work.


## Method Overview

![DSRCNet architecture](assets/architecture.png)

*Overview of DSRCNet: a dynamic mask generation (MG) module produces stitching masks from current predictions, and voxel-level region consistency regularization ties together the labeled, unlabeled and stitched-image predictions.*

## Results

![Qualitative comparison on LA](assets/results.png)

*Qualitative comparison on the left atrium (LA) dataset with 5%, 10% and 20% labeled data. DSRCNet (Ours) recovers finer boundary details than UA-MT, SASSNet, DTC, MCNet and CCNet, especially in the low-label regime.*

## Paper

[Dynamic Mask Stitching-Guided Region Consistency for Semi-Supervised 3D Medical Image Segmentation](https://doi.org/10.1016/j.eswa.2025.128547), *Expert Systems with Applications*, 2025.

## Citation

```bibtex
@article{wang2025dynamic,
  title={Dynamic mask stitching-guided region consistency for semi-supervised 3D medical image segmentation},
  author={Wang, Jiahui and Ruan, Dongsheng and Li, Yang and Tan, Tao and Wu, Lianming and Yang, Guang and Jiang, Mingfeng},
  journal={Expert Systems with Applications},
  volume={292},
  pages={128547},
  year={2025},
  doi={10.1016/j.eswa.2025.128547}
}
```
