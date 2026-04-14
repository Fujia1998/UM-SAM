import os
import cv2
import numpy as np
import h5py

import SimpleITK as sitk
import torch.nn.functional as F
import torchvision.transforms as T

import timm
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import pandas as pd
from skimage import measure
from collections import defaultdict
from utils.utils import *
import warnings
warnings.filterwarnings('ignore')


def extract_stage_features(
    stage,
    dir_root,
    dir_root_sam,
    model,
    transform,
    transform_label,
    target_label_size,
    device,
):
    """
    Extract ROI-level DINO features for one stage.
    Returns a dict with:
        X: [N, C]
        y: [N]
        names: list[str]
        rois: list[int]
        aspect_ratios: [N]
    """
    dir_image = f'{dir_root}/image/{stage}'
    dir_label = f'{dir_root}/label/{stage}'
    dir_roi = f'{dir_root_sam}/rois_nii_post/{stage}'

    X, y = [], []
    names, rois, aspect_ratios = [], [], []

    num_rois, num_pos_roi = 0, 0
    cases = sorted(os.listdir(dir_image))

    for case_idx in tqdm(range(len(cases)), desc=f'Extract {stage}'):
        case = cases[case_idx]
        filename = case.split('.')[0]

        label_volume_itk = sitk.ReadImage(f'{dir_label}/{case}')
        label_volume = sitk.GetArrayFromImage(label_volume_itk).squeeze()

        image_volume = sitk.GetArrayFromImage(sitk.ReadImage(f'{dir_image}/{case}')).squeeze()
        image_volume = image_volume * 255

        mask_volume = sitk.GetArrayFromImage(sitk.ReadImage(f'{dir_roi}/{case}')).squeeze()
        mask_volume[mask_volume > 0] = 1

        for idx_slice in range(image_volume.shape[0]):
            image = image_volume[idx_slice]
            label = label_volume[idx_slice]
            mask = mask_volume[idx_slice]
            name = filename + '_slice_' + str(idx_slice + 1)

            # DINO feature of the whole slice
            feature = get_image_feature(image, model, transform, device)

            if mask.sum() > 0:
                labeled_mask, num_label = measure.label(mask, background=0, return_num=True)

                for label_idx in range(1, num_label + 1):
                    mask_idx = (labeled_mask == label_idx).astype(np.uint8)
                    if mask_idx.sum() == 0:
                        continue

                    # Resize ROI mask to match feature map size for ROI pooling
                    mask_idx_transform = get_transformed(mask_idx * 255, transform_label)
                    mask_idx_transform = F.interpolate(
                        mask_idx_transform.unsqueeze(0),
                        size=target_label_size,
                        mode='nearest'
                    ).squeeze(1).numpy()   # [1, 14, 14]

                    feature_roi = feature * mask_idx_transform

                    if (not np.isnan(feature_roi).any()) and (feature_roi.sum() != 0):
                        # ROI pooling
                        roi_region_flatten = mask_idx_transform.reshape(-1)
                        feature_roi_flatten = feature_roi.reshape(feature_roi.shape[0], -1)

                        valid_region = (roi_region_flatten != 0)
                        if valid_region.sum() == 0:
                            continue

                        feature_roi_mean = np.mean(feature_roi_flatten[:, valid_region], axis=1)

                        # ROI label
                        overlap = mask_idx * label
                        if overlap.sum() > mask_idx.sum() / 3:
                            roi_label = 1
                            num_pos_roi += 1
                        else:
                            roi_label = 0

                        # Aspect ratio: long side / short side
                        _, h, w = bbox_data_height_width(mask_idx)
                        if h == 0 or w == 0:
                            continue
                        aspect_ratio = max(h, w) / (min(h, w) + 1e-6)

                        X.append(feature_roi_mean.astype(np.float32))
                        y.append(roi_label)
                        names.append(name)
                        rois.append(int(label_idx))
                        aspect_ratios.append(float(aspect_ratio))
                        num_rois += 1

    print(f'{stage}: total ROI = {num_rois}, positive ROI = {num_pos_roi}')

    X = np.stack(X, axis=0) if len(X) > 0 else np.empty((0, 768), dtype=np.float32)
    y = np.array(y, dtype=np.int64)
    aspect_ratios = np.array(aspect_ratios, dtype=np.float32)

    return {
        'X': X,
        'y': y,
        'names': names,
        'rois': rois,
        'aspect_ratios': aspect_ratios,
    }


def select_target_cluster_by_aspect_ratio(cluster_labels, aspect_ratios, num_clusters):
    """
    For each cluster, compute mean aspect ratio.
    Select the cluster whose mean aspect ratio is closest to 1.
    """
    cluster_mean_aspect_ratio = {}
    cluster_counts = {}

    for cluster_idx in range(num_clusters):
        ratios_this_cluster = aspect_ratios[cluster_labels == cluster_idx]
        cluster_counts[cluster_idx] = len(ratios_this_cluster)

        if len(ratios_this_cluster) > 0:
            cluster_mean_aspect_ratio[cluster_idx] = float(np.mean(ratios_this_cluster))
        else:
            cluster_mean_aspect_ratio[cluster_idx] = np.inf

    print('\nAverage aspect ratio of each cluster:')
    for cluster_idx in range(num_clusters):
        print(
            f'cluster {cluster_idx}: '
            f'count = {cluster_counts[cluster_idx]}, '
            f'mean_aspect_ratio = {cluster_mean_aspect_ratio[cluster_idx]:.4f}'
        )

    target_cluster_idx = min(
        cluster_mean_aspect_ratio.keys(),
        key=lambda k: abs(cluster_mean_aspect_ratio[k] - 1.0)
    )

    print(f'\nSelected target cluster index: {target_cluster_idx}')
    return target_cluster_idx, cluster_mean_aspect_ratio, cluster_counts



def evaluate_stage_by_target_cluster(
    stage,
    stage_data,
    cluster_labels_stage,
    target_cluster_idx,
    dir_root,
    dir_cluster_save,
):
    """
    Convert ROI-level cluster selection into slice-level binary prediction:
        if a slice has any ROI in target cluster -> pred = 1 else 0
    """
    target_indices = np.where(cluster_labels_stage == target_cluster_idx)[0]

    target_names = [stage_data['names'][i] for i in target_indices]
    target_rois = [stage_data['rois'][i] for i in target_indices]

    # one slice may contain multiple ROI ids
    roi_map = defaultdict(list)
    for n, r in zip(target_names, target_rois):
        roi_map[n].append(r)

    dir_label = f'{dir_root}/label/{stage}'

    total_num_slices = 0
    csv_rows = []
    label_gt, label_pred = [], []

    filenames = sorted(os.listdir(dir_label))
    for filename in filenames:
        filename_no_ext = filename.split('.')[0]
        label_v = sitk.GetArrayFromImage(sitk.ReadImage(f'{dir_label}/{filename}')).squeeze()
        num_slices = label_v.shape[0]
        total_num_slices += num_slices

        for i in range(num_slices):
            slice_name = f'{filename_no_ext}_slice_{i+1}'
            label = label_v[i]
            label_cls = 0 if label.sum() == 0 else 1

            if slice_name in roi_map:
                pred_cls = 1
                roi_name = '|'.join(map(str, roi_map[slice_name]))
            else:
                pred_cls = 0
                roi_name = 'none'

            label_gt.append(label_cls)
            label_pred.append(pred_cls)
            csv_rows.append({
                "filename": slice_name,
                "roi": roi_name,
                "label": label_cls,
                "pred": pred_cls
            })

    cm = confusion_matrix(label_gt, label_pred)
    TN = cm[0, 0]
    FP = cm[0, 1]
    FN = cm[1, 0]
    TP = cm[1, 1]

    acc = accuracy_score(label_gt, label_pred)
    prec = precision_score(label_gt, label_pred, zero_division=0)
    recall = recall_score(label_gt, label_pred, zero_division=0)
    f1 = f1_score(label_gt, label_pred, zero_division=0)

    print(f'\n===== {stage} =====')
    print(cm)
    print('specificity:', round(TN / (TN + FP + 1e-6), 4))
    print('sensitivity:', round(TP / (FN + TP + 1e-6), 4))
    print('acc / prec / recall / f1:',
          round(acc, 4), round(prec, 4), round(recall, 4), round(f1, 4))
    print('total slice number:', total_num_slices)

    output_csv = f'{dir_cluster_save}/DINO_kmeans_{stage}.csv'
    dataframe = pd.DataFrame(csv_rows, columns=["filename", "roi", "label", "pred"])
    dataframe.to_csv(output_csv, index=False)

    return {
        'cm': cm,
        'acc': acc,
        'prec': prec,
        'recall': recall,
        'f1': f1
    }


def visualize_tsne_train_only(X_train, y_train, cluster_labels_train, random_state, dir_cluster_save):
    """
    t-SNE is used only for visualization, and only on training features.
    It does not affect clustering or cluster selection.
    """
    print('\nRunning t-SNE on train set only for visualization...')
    tsne = TSNE(
        n_components=2,
        perplexity=30,
        learning_rate=200,
        max_iter=1000,
        random_state=random_state
    )
    X_train_embedded = tsne.fit_transform(X_train)

    plt.figure()
    scatter = plt.scatter(X_train_embedded[:, 0], X_train_embedded[:, 1], c=y_train, cmap='viridis', s=8)
    plt.colorbar(scatter)
    plt.title(f't-SNE of TRAIN DINO features colored by ROI label (seed={random_state})')
    plt.xlabel('t-SNE feature 1')
    plt.ylabel('t-SNE feature 2')
    plt.tight_layout()
    plt.savefig(f'{dir_cluster_save}/tsne_train_label.png', dpi=300)
    plt.close()

    plt.figure()
    scatter = plt.scatter(X_train_embedded[:, 0], X_train_embedded[:, 1], c=cluster_labels_train, cmap='tab10', s=8)
    plt.colorbar(scatter)
    plt.title(f't-SNE of TRAIN DINO features colored by cluster (seed={random_state})')
    plt.xlabel('t-SNE feature 1')
    plt.ylabel('t-SNE feature 2')
    plt.tight_layout()
    plt.savefig(f'{dir_cluster_save}/tsne_train_cluster.png', dpi=300)
    plt.close()




if __name__ == '__main__':
    random_state = 3407
    np.random.seed(random_state)
    torch.manual_seed(random_state)
    torch.cuda.manual_seed_all(random_state)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model_name = 'vit_base_patch16_224_dino'   # or 'vit_base_patch8_224_dino'
    num_clusters = 8
    target_label_size = (14, 14)
    margin = 224

    dir_root = './data/volume'
    dir_root_sam = './SAM_results'
    dir_cluster_save = f'{dir_root_sam}/cluster_{margin}_{model_name}_no_leakage'
    os.makedirs(dir_cluster_save, exist_ok=True)

    stages = ['train', 'valid', 'test']
    
    model = timm.create_model(model_name, pretrained=True).to(device)
    model.eval()

    transform = T.Compose([
        T.CenterCrop((margin * 2, margin * 2)),
        T.Resize((224, 224)),
        T.ToTensor()
    ])

    transform_label = T.Compose([
        T.CenterCrop((margin * 2, margin * 2)),
        T.ToTensor()
    ])

    all_stage_data = {}
    for stage in stages:
        all_stage_data[stage] = extract_stage_features(
            stage=stage,
            dir_root=dir_root,
            dir_root_sam=dir_root_sam,
            model=model,
            transform=transform,
            transform_label=transform_label,
            target_label_size=target_label_size,
            device=device,
        )

    X_train = all_stage_data['train']['X']
    y_train = all_stage_data['train']['y']
    X_valid = all_stage_data['valid']['X']
    y_valid = all_stage_data['valid']['y']
    X_test = all_stage_data['test']['X']
    y_test = all_stage_data['test']['y']

    print('\nFeature shapes:')
    print('train:', X_train.shape, y_train.shape)
    print('valid:', X_valid.shape, y_valid.shape)
    print('test :', X_test.shape, y_test.shape)

    print('\nFitting KMeans on TRAIN features only...')
    kmeans = KMeans(
        n_clusters=num_clusters,
        init='k-means++',
        random_state=random_state,
        n_init=10
    )
    kmeans.fit(X_train)

    cluster_labels_train = kmeans.predict(X_train)
    cluster_labels_valid = kmeans.predict(X_valid)
    cluster_labels_test = kmeans.predict(X_test)

    # save centers
    cluster_centers = kmeans.cluster_centers_
    np.save(f'{dir_cluster_save}/Cluster_centers_kmeans_train_feature.npy', cluster_centers)


    target_cluster_idx, cluster_mean_aspect_ratio, cluster_counts = select_target_cluster_by_aspect_ratio(
        cluster_labels=cluster_labels_train,
        aspect_ratios=all_stage_data['train']['aspect_ratios'],
        num_clusters=num_clusters
    )

    fetal_brain_idx = [target_cluster_idx]
    print(f'\nfetal_brain_idx = {fetal_brain_idx}')

    # save cluster statistics
    cluster_stat_rows = []
    for cid in range(num_clusters):
        cluster_stat_rows.append({
            'cluster_idx': cid,
            'count': cluster_counts[cid],
            'mean_aspect_ratio': cluster_mean_aspect_ratio[cid],
            'distance_to_1': abs(cluster_mean_aspect_ratio[cid] - 1.0)
        })
    pd.DataFrame(cluster_stat_rows).to_csv(
        f'{dir_cluster_save}/cluster_aspect_ratio_statistics.csv', index=False
    )

    # eval_train = evaluate_stage_by_target_cluster(
    #     stage='train',
    #     stage_data=all_stage_data['train'],
    #     cluster_labels_stage=cluster_labels_train,
    #     target_cluster_idx=target_cluster_idx,
    #     dir_root=dir_root,
    #     dir_cluster_save=dir_cluster_save,
    # )

    # eval_valid = evaluate_stage_by_target_cluster(
    #     stage='valid',
    #     stage_data=all_stage_data['valid'],
    #     cluster_labels_stage=cluster_labels_valid,
    #     target_cluster_idx=target_cluster_idx,
    #     dir_root=dir_root,
    #     dir_cluster_save=dir_cluster_save,
    # )

    # eval_test = evaluate_stage_by_target_cluster(
    #     stage='test',
    #     stage_data=all_stage_data['test'],
    #     cluster_labels_stage=cluster_labels_test,
    #     target_cluster_idx=target_cluster_idx,
    #     dir_root=dir_root,
    #     dir_cluster_save=dir_cluster_save,
    # )