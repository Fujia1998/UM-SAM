# Code for UM-SAM (MICCAI 2025)

This repository is the official code for `UM-SAM: Unsupervised Medical Image Segmentation Using Knowledge Distillation from Segment Anything Model`.

If you use this toolkit, please cite the following paper:
- J. Fu, H. Li, T. Tao, S. Zhang, G. Wang, UM-SAM: Unsupervised Medical Image Segmentation Using Knowledge Distillation from Segment Anything Model, in: MICCAI, 2025, pp. 616-626.

BibTeX entry:

    @inproceedings{fu2025sam,
    title={UM-SAM: Unsupervised Medical Image Segmentation Using Knowledge Distillation from Segment Anything Model},
    author={Fu, Jia and Li, He and Lu, Tao and Zhang, Shaoting and Wang, Guotai},
    booktitle={International Conference on Medical Image Computing and Computer-Assisted Intervention},
    pages={616--626},
    year={2025},
    organization={Springer}
    }


## Quick start

### 1. Generate and sort ROIs from SAM
- Prepare [SAM checkpoint](https://github.com/facebookresearch/segment-anything) for inference.

- Generate ROIs using `generate_sam_rois_sort.py`.


### 2. Generate DINO featrues and clustering to generate pseudo labels.
- Prepare [DINO checkpoint](https://huggingface.co/timm/vit_base_patch16_224.dino) for feature generation.

- Generate DINO features and select target ROIs as pseudo labels using `pseudo_label_generation_DINO_feature_clustering.py`.


### 3. Train segmentation model with triple KD.
- Train the segmentation model using `train_segmentation_model.py`