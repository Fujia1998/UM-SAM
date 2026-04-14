import os
import cv2
import torch
import SimpleITK as sitk
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator, SamPredictor
from utils.utils import *
from utils.utils_sam import *


def load_model(model_type, sam_checkpoint):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
    sam.to(device=device)

    mask_generator = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=32,
        pred_iou_thresh=0.86,
        stability_score_thresh=0.92,
        crop_n_layers=1,
        crop_n_points_downscale_factor=2,
        min_mask_region_area=100,  # Requires open-cv to run post-processing
    )

    return mask_generator


if __name__ == "__main__":
    mask_generator = load_model(
        model_type="vit_h",
        sam_checkpoint=
        "./sam_vit_h_4b8939.pth")

    stages = ['valid']
    dir_save = "./SAM_results"
    dir_root = "./data/volume"
    for stage in stages:
        dir = f'{dir_root}/image/{stage}'
        dir_roi_overlap = f'{dir_save}/rois_png/{stage}'
        dir_mask = f'{dir_save}/rois_nii/{stage}'
        dir_mask_post = f'{dir_save}/rois_nii_post/{stage}'
        os.makedirs(dir_roi_overlap, exist_ok=True)
        os.makedirs(dir_mask, exist_ok=True)
        os.makedirs(dir_mask_post, exist_ok=True)

        # filenames = sorted(os.listdir(dir), reverse=True)
        filenames = ['shensiqian']
        for filename in filenames:
            image_itk = sitk.ReadImage(f'{dir}/{filename}')
            spacing = image_itk.GetSpacing()
            image_volume = sitk.GetArrayFromImage(image_itk).squeeze()
            label_volume = sitk.GetArrayFromImage(
                sitk.ReadImage(
                    f'{dir_root}/label/{stage}/{filename}')).squeeze()
            save_name = filename.split('.')[0]
            print('begin', save_name)

            mask_volume = np.zeros_like(image_volume, dtype=np.int64)
            for idx in range(9, 10):
                slice_name = f'{save_name}_slice_{idx+1}.png'
                image = image_volume[idx]
                image = max_min_norm(image) * 255
                image = image.astype('uint8')
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

                # min area and max area of predicted masks
                watershed = image.min() + (image.max() - image.min()) * 0.1
                region = np.zeros_like(image[:, :, 0])
                region[image[:, :, 0] > watershed] = 1
                region_bbox = crop_bbox(region)
                max_area = region_bbox.shape[0] * region_bbox.shape[1] / 4
                min_area = region_bbox.shape[0] * region_bbox.shape[1] / 100

                masked_image = image * region.reshape(region.shape[0],
                                                      region.shape[1], 1)
                masks = mask_generator.generate(masked_image)

                plt.figure(figsize=(20, 20))
                plt.imshow(image)
                mask_volume = show_mask_filter(image, mask_volume, idx, masks, min_area, max_area, length_ratio=2, area_ratio=1.6)
                plt.axis('off')
                plt.savefig(f'{dir_roi_overlap}/{slice_name}',
                            bbox_inches='tight',
                            pad_inches=0)
                plt.close()

                # plt.figure(figsize=(20, 20))
                # plt.imshow(image)
                # mask = show_anns(image, masks, min_area)
                # plt.axis('off')
                # plt.savefig(f'{dir_roi_overlap}/{slice_name}', bbox_inches='tight', pad_inches=0)
                # plt.close()

                # mask_volume[idx] = mask
                print('finished:', slice_name)

            # mask_volume[mask_volume > 0] = 1
            mask_volume = mask_volume.astype(label_volume.dtype)
            mask_volume_itk = sitk.GetImageFromArray(mask_volume)
            mask_volume_itk.CopyInformation(image_itk)
            sitk.WriteImage(mask_volume_itk, f'{dir_mask}/{filename}')

            mask_volume = ConnectComponentSortShape(mask_volume,
                                                    spacing,
                                                    min_volume=1e5,
                                                    max_ratio=4)
            mask_volume = ConnectComponentSortDepth(mask_volume, k=2)

            mask_itk = sitk.GetImageFromArray(mask_volume)
            mask_itk.CopyInformation(image_itk)
            sitk.WriteImage(mask_itk, f'{dir_mask_post}/{filename}')
            