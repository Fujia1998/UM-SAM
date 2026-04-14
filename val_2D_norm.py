import os
import numpy as np
import torch
from medpy import metric
from scipy.ndimage import zoom
from skimage import measure

def calculate_metric_percase(pred, gt, voxelspacing=None):
    pred[pred > 0] = 1
    gt[gt > 0] = 1

    if pred.sum() > 0:
        dice = metric.binary.dc(pred, gt)
    else:
        dice = 0
    return dice

def largestConnectComponent(img):
    binaryimg = img
    label_image, num = measure.label(binaryimg, background=0, return_num=True)
    areas = [r.area for r in measure.regionprops(label_image)]
    areas.sort()
    # print(num)
    if len(areas) > 1:
        for region in measure.regionprops(label_image):
            if region.area < areas[-1]:
                # print(region.area)
                for coordinates in region.coords:
                    label_image[coordinates[0], coordinates[1]] = 0
    label_image = label_image.astype(np.int8)
    label_image[np.where(label_image > 0)] = 1
    return label_image

def test_single_volume(image, label, net, classes, patch_size=[256, 256]):
    image, label = image.squeeze(0).cpu().detach().numpy(), label.squeeze(0).cpu().detach().numpy()
    if len(image.shape) == 3:
        prediction = np.zeros_like(label)
        for ind in range(image.shape[0]):
            slice = image[ind, :, :]
            slice = (slice - slice.mean()) / slice.std()
            
            x, y = slice.shape[0], slice.shape[1]
            slice = zoom(slice, (patch_size[0] / x, patch_size[1] / y), order=0)
            input = torch.from_numpy(slice).unsqueeze(0).unsqueeze(0).float().cuda()
            net.eval()
            with torch.no_grad():
                out = torch.argmax(torch.softmax(net(input), dim=1), dim=1).squeeze(0)
                out = out.cpu().detach().numpy()
                pred = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
                prediction[ind] = pred
                
    metric_list = []
    for i in range(1, classes):
        metric_list.append(calculate_metric_percase(prediction == i, label == i))
    # print(metric_list[0])
    
    return metric_list


def test_single_volume_ds(image, label, net, classes, patch_size=[256, 256]):
    image, label = image.squeeze(0).cpu().detach(
    ).numpy(), label.squeeze(0).cpu().detach().numpy()
    if len(image.shape) == 3:
        prediction = np.zeros_like(label)
        for ind in range(image.shape[0]):
            slice = image[ind, :, :]
            x, y = slice.shape[0], slice.shape[1]
            slice = zoom(
                slice, (patch_size[0] / x, patch_size[1] / y), order=0)
            input = torch.from_numpy(slice).unsqueeze(
                0).unsqueeze(0).float().cuda()
            net.eval()
            with torch.no_grad():
                output_main, _, _, _ = net(input)
                out = torch.argmax(torch.softmax(
                    output_main, dim=1), dim=1).squeeze(0)
                out = out.cpu().detach().numpy()
                pred = zoom(
                    out, (x / patch_size[0], y / patch_size[1]), order=0)
                prediction[ind] = pred
    else:
        input = torch.from_numpy(image).unsqueeze(
            0).unsqueeze(0).float().cuda()
        net.eval()
        with torch.no_grad():
            output_main, _, _, _ = net(input)
            out = torch.argmax(torch.softmax(
                output_main, dim=1), dim=1).squeeze(0)
            prediction = out.cpu().detach().numpy()
    metric_list = []
    for i in range(1, classes):
        metric_list.append(calculate_metric_percase(
            prediction == i, label == i))
    return metric_list


def test_single_volume_cct(image, label, net, classes, patch_size=[256, 256]):
    image, label = image.squeeze(0).cpu().detach(
    ).numpy(), label.squeeze(0).cpu().detach().numpy()
    if len(image.shape) == 3:
        prediction = np.zeros_like(label)
        for ind in range(image.shape[0]):
            slice = image[ind, :, :]
            x, y = slice.shape[0], slice.shape[1]
            slice = zoom(
                slice, (patch_size[0] / x, patch_size[1] / y), order=0)
            input = torch.from_numpy(slice).unsqueeze(
                0).unsqueeze(0).float().cuda()
            net.eval()
            with torch.no_grad():
                output_main = net(input)[0]
                out = torch.argmax(torch.softmax(
                    output_main, dim=1), dim=1).squeeze(0)
                out = out.cpu().detach().numpy()
                pred = zoom(
                    out, (x / patch_size[0], y / patch_size[1]), order=0)
                prediction[ind] = pred
    else:
        input = torch.from_numpy(image).unsqueeze(
            0).unsqueeze(0).float().cuda()
        net.eval()
        with torch.no_grad():
            output_main, _, _, _ = net(input)
            out = torch.argmax(torch.softmax(
                output_main, dim=1), dim=1).squeeze(0)
            prediction = out.cpu().detach().numpy()
    metric_list = []
    for i in range(1, classes):
        metric_list.append(calculate_metric_percase(
            prediction == i, label == i))
    return metric_list


def largestConnectComponent_slice(img):
    binaryimg = img
    label_image, num = measure.label(binaryimg, background=0, return_num=True)
    areas = [r.area for r in measure.regionprops(label_image)]
    areas.sort()
    # print(num)
    if len(areas) > 1:
        for region in measure.regionprops(label_image):
            if region.area < areas[-1]:
                # print(region.area)
                for coordinates in region.coords:
                    label_image[coordinates[0], coordinates[1]] = 0
    label_image = label_image.astype(np.int8)
    label_image[np.where(label_image > 0)] = 1
    return label_image

def largestConnectComponent_volume(img):
    binaryimg = img
    label_image, num = measure.label(binaryimg, background=0, return_num=True)
    if num > 1:
        areas = [r.area for r in measure.regionprops(label_image)]
        # print("----\n", areas)
        areas.sort()
        ratio = areas[-1] / areas[-2]
        if ratio > 3:
            thresh = areas[-1]
        else:
            thresh = areas[-2]
        for region in measure.regionprops(label_image):            
            if region.area < thresh:
                # print(region.area, thresh)
                for coordinates in region.coords:
                    label_image[coordinates[0], coordinates[1]] = 0
    label_image = label_image.astype(np.int8)
    label_image[np.where(label_image > 0)] = 1
    return label_image

