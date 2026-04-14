import numpy as np
import matplotlib.pyplot as plt
from utils.utils import crop_bbox 
from skimage import measure


COLOR_TABLE = [(0, 0, 0), (222, 148, 80), (147, 71, 238), (187, 19, 208), (98, 43, 249), (166, 58, 136), (202, 45, 114),
               (103, 209, 30), (235, 57, 90), (18, 14, 75), (209, 156, 101), (230, 13, 166), (200, 150, 134),
               (242, 6, 88), (250, 186, 207), (144, 173, 28), (232, 28, 225), (27, 245, 217), (82, 143, 39),
               (168, 222, 137), (121, 126, 101), (36, 222, 26), (96, 52, 68), (14, 120, 179), (132, 237, 87),
               (119, 189, 121), (11, 51, 121), (6, 62, 102), (99, 164, 25), (203, 156, 88), (246, 212, 161),
               (216, 96, 246), (227, 98, 136), (243, 246, 208), (171, 20, 38), (45, 57, 144), (35, 71, 130),
               (162, 204, 152), (80, 192, 81), (80, 68, 237), (54, 200, 25), (89, 126, 121), (229, 73, 134),
               (156, 249, 101), (253, 73, 35), (13, 54, 156), (187, 142, 9), (55, 33, 114), (160, 135, 174),
               (182, 187, 236), (64, 80, 115), (58, 218, 247), (20, 107, 222), (7, 83, 48), (217, 193, 130),
               (233, 102, 178), (125, 226, 119), (39, 54, 158), (106, 193, 45), (174, 98, 216), (21, 38, 98),
               (135, 147, 55), (211, 157, 122), (51, 128, 146), (181, 163, 89), (145, 87, 153), (239, 130, 152),
               (138, 71, 107), (170, 186, 210), (19, 196, 2), (248, 167, 29), (209, 182, 193), (177, 226, 23),
               (214, 223, 197), (74, 187, 51), (60, 12, 39), (94, 234, 136), (188, 154, 128), (155, 30, 210),
               (225, 40, 55), (36, 3, 222), (43, 31, 148), (109, 206, 121), (74, 209, 56), (184, 20, 170),
               (83, 152, 69), (43, 97, 155), (166, 13, 176), (97, 58, 36), (35, 109, 26), (21, 27, 163), (30, 181, 88),
               (27, 54, 18), (54, 96, 202), (59, 170, 176), (124, 32, 10), (60, 252, 230), (240, 75, 163),
               (110, 184, 56), (126, 204, 158), (210, 149, 89), (83, 33, 33), (91, 156, 207), (159, 98, 144),
               (147, 67, 249), (65, 112, 172), (8, 94, 186), (106, 252, 95), (56, 235, 12), (35, 16, 64),
                (198, 238, 160), (5, 204, 214), (30, 98, 242), (36, 253, 61), (73, 144, 213), (53, 130, 252),
               (243, 75, 41), (18, 150, 252), (40, 117, 236)]



def show_anns(image, anns, min_area):
    if len(anns) == 0:
        return
    sorted_anns = sorted(anns, key=(lambda x: x['area']), reverse=True)
    ax = plt.gca()
    ax.set_autoscale_on(False)

    img = np.ones((sorted_anns[0]['segmentation'].shape[0],
                   sorted_anns[0]['segmentation'].shape[1], 4))
    img[:, :, 3] = 0

    mask = np.zeros_like(image[:, :, 0], dtype=np.int64)
    idx_roi = 0
    for ann in sorted_anns:
        m = ann['segmentation']
        if m.sum() > min_area:
            idx_roi += 1
            mask += (m * idx_roi)
            color = np.array(COLOR_TABLE[idx_roi]) / 255.0
            color_mask = np.concatenate([list(color), [0.35]])
            img[m] = color_mask

    ax.imshow(img)
    return mask


def show_mask_filter(image, mask, idx_slice, anns, min_area, max_area, length_ratio=2, area_ratio=2, dir_save=None):
    if len(anns) == 0:
        return
    sorted_anns = sorted(anns, key=(lambda x: x['area']), reverse=True)
    ax = plt.gca()
    ax.set_autoscale_on(False)

    idx_roi = 0
    img = np.ones((sorted_anns[0]['segmentation'].shape[0],
                  sorted_anns[0]['segmentation'].shape[1], 4))
    img[:, :, 3] = 0

    for ann in sorted_anns:
        m, area = ann['segmentation'], ann['area']
        if area > 100:
            idx_roi += 1
            if (area > min_area) and (area < max_area):
                if length_ratio is not None:
                    ratio = ann['bbox'][2] / ann['bbox'][3]
                    bbox_area = ann['bbox'][2] * ann['bbox'][3]
                    if (ratio < length_ratio) and (ratio > 1 / length_ratio) and (area > bbox_area / area_ratio):
                        roi = image * m.reshape(m.shape[0], m.shape[1], 1)
                        roi = crop_bbox(roi)
                        if roi.max() > image.max() / 5:
                            mask[idx_slice] += idx_roi * ann['segmentation']
                            color = np.array(COLOR_TABLE[idx_roi]) / 255.0
                            color_mask = np.concatenate([list(color), [0.35]])
                            img[m] = color_mask
    ax.imshow(img)
    return mask



def ConnectComponentSortDepth(binaryimg, k=1):    
    label_image, num = measure.label(binaryimg, background=0, return_num=True)
    depth = [r.bbox[3] - r.bbox[0] for r in measure.regionprops(label_image)]
    depth.sort()
    
    if num > 1:
        for region in measure.regionprops(label_image):
            D = (region.bbox[3] - region.bbox[0])
            if D < depth[-k]:
                for coordinates in region.coords:
                    label_image[coordinates[0], coordinates[1], coordinates[2]] = 0
                
    label_image[label_image > 1] = 1
    label_image = label_image.astype(np.int8)
    
    return label_image


def ConnectComponentSortShape(binaryimg, spacing, min_volume=1e5, max_ratio=1.5):    
    label_image, num = measure.label(binaryimg, background=0, return_num=True)
    depth = [r.bbox[3] - r.bbox[0] for r in measure.regionprops(label_image)]
    depth.sort()
    
    if num > 1:
        for region in measure.regionprops(label_image):
            D, H, W = (region.bbox[3] - region.bbox[0]), (region.bbox[4] - region.bbox[1]), (region.bbox[5] - region.bbox[2])
            D, H, W = D * spacing[2], H * spacing[0], W * spacing[1]
            ratio = max(D, H, W) / min(D, H, W)
            volume_size = D * H * W
            if (D > 1.5 * max(H, W)) or (volume_size < min_volume) or (ratio > max_ratio):
                for coordinates in region.coords:
                    label_image[coordinates[0], coordinates[1], coordinates[2]] = 0
                
    label_image[label_image > 1] = 1
    label_image = label_image.astype(np.int8)
    
    return label_image