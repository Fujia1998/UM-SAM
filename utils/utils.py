import numpy as np
from PIL import Image
import torch

def crop_bbox(data):
    mask = (data != 0)
    brain_voxels = np.where(mask != 0)
    minXidx = int(np.min(brain_voxels[0]))
    maxXidx = int(np.max(brain_voxels[0]))
    minYidx = int(np.min(brain_voxels[1]))
    maxYidx = int(np.max(brain_voxels[1]))

    data_bboxed = data[minXidx:maxXidx+1, minYidx:maxYidx+1]
    return data_bboxed


def max_min_norm(image):
    image = (image - image.min()) / (image.max() - image.min() + 1e-6)
    return image

def gamma_correction(image, gamma=0.7):
    v_min, v_max = image.min(), image.max()
    image_gamma = np.power(image, gamma) * (v_max - v_min) + v_min
    return image_gamma


def bbox_data_height_width(data):
    mask = (data > 0)
    voxels = np.where(mask != 0)
    minXidx = int(np.min(voxels[0]))
    maxXidx = int(np.max(voxels[0]))
    minYidx = int(np.min(voxels[1]))
    maxYidx = int(np.max(voxels[1]))
    bbox_data = data[minXidx:maxXidx+1, minYidx:maxYidx+1]
    height, width = maxXidx+1-minXidx, maxYidx+1-minYidx
    return bbox_data, height, width


def get_area_thresh(image, min_ratio=0.01, max_ratio=0.15):
    image = max_min_norm(image) * 255
    watershed = image.min() + (image.max() - image.min()) * 0.120
    region = np.zeros_like(image)
    region[image > watershed] = 1
    region_bbox = crop_bbox(region)
    min_area = region_bbox.sum() * min_ratio
    max_area = region_bbox.sum() * max_ratio
    return min_area, max_area

def get_transformed(data, transform):
    data = Image.fromarray(np.uint8(data))
    input_tensor = transform(data)
    return input_tensor


def get_image_feature(image, model, transform):
    image = Image.fromarray(np.uint8(image))
    input_tensor = transform(image).unsqueeze(0)

    input_tensor = torch.hstack([input_tensor, input_tensor, input_tensor])
    input_tensor = input_tensor.cuda()
    with torch.no_grad():
        feature = model.forward_features(input_tensor)
        
    feature = feature[:, 1:, :]
    B, N, C = feature.shape
    H = W = int(N ** 0.5)
    feature = feature.permute(0, 2, 1).reshape(B, C, H, W)
    
    return feature.squeeze(0).cpu().numpy()