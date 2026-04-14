import argparse
import logging
import os
import random
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.nn.modules.loss import MSELoss
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from networks.net_factory import net_factory
from utils import losses
from val_2D_norm import test_single_volume
import torch.nn.functional as F
from torch.cuda.amp import GradScaler
from torch import autocast
from utils.util_reproducibility import *
from utils.util_loss import *
from utils.utils import *

import SimpleITK as sitk
from scipy import ndimage
from scipy.ndimage import zoom


def random_rot_flip(image, label, sam_feature):
    k = np.random.randint(0, 4)
    image = np.rot90(image, k)
    label = np.rot90(label, k)
    sam_feature = np.rot90(sam_feature, k, axes=(1,2))

    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()
    label = np.flip(label, axis=axis).copy()
    sam_feature = np.flip(sam_feature, axis=axis+1).copy()

    return image, label, sam_feature


def random_rotate(image, label, sam_feature, cval):
    angle = np.random.randint(-20, 20)
    image = ndimage.rotate(image, angle, order=1, reshape=False, axes=(1, 0))
    label = ndimage.rotate(label, angle, order=0, reshape=False, axes=(1, 0), mode="constant", cval=cval)
    sam_feature = ndimage.rotate(sam_feature, angle, order=0, reshape=False, axes=(2, 1))

    return image, label, sam_feature


def random_noise(image):
    mean, std = image.mean(), image.std()
    gaussian_noise = np.random.normal(mean, 0.1 * std, (image.shape[0], image.shape[1]))
    image = image + gaussian_noise
    return image


class RandomGenerator(object):
    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image, label, sam_feature = sample['image'], sample['label'], sample['sam_feature']
        if random.random() > 0.5:
            image, label, sam_feature = random_rot_flip(image, label, sam_feature)
        elif random.random() > 0.5:
            image, label,  sam_feature = random_rotate(image, label, sam_feature, cval=0)
        
        image = random_noise(image)
        x, y = image.shape
        image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=0)
        label = zoom(label, (self.output_size[0] / x, self.output_size[1] / y), order=0)

        image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)
        label = torch.from_numpy(label.astype(np.uint8))
        sam_feature = torch.from_numpy(sam_feature.astype(np.float32)).unsqueeze(0)

        sample = {'image': image, 'label': label, 'sam_feature': sam_feature}
        
        return sample


class BaseDatasets_fetal(Dataset):
    def __init__(self, base_dir=None, split='train', transform=None, sup='label', sup_region='sam_rois'):        
        self.sample_list = []
        self.split = split
        self.transform = transform
        if split == 'train':
            self._base_dir = base_dir
        else:
            self._base_dir = base_dir.replace('slice', 'volume')

        self.sample_list = os.listdir(f'{self._base_dir}/{sup}/{self.split}')
        self.sup = sup
        self.sup_region = sup_region

    def __len__(self):
        return len(self.sample_list)
    
    def __getitem__(self, idx):
        case = self.sample_list[idx]
        if self.split == 'train':
            image = sitk.GetArrayFromImage(sitk.ReadImage(f'{self._base_dir}/image/{self.split}/{case}')).squeeze()
            label = sitk.GetArrayFromImage(sitk.ReadImage(f'{self._base_dir}/{self.sup}/{self.split}/{case}')).squeeze()

            filename = case.split('.')[0]
            sam_feature = np.load(f'{self._base_dir}/sam_embedding_last/{self.split}/{filename}.npy')
            # sam_feature = np.load(f'{self._base_dir}/sam_embedding_last/{filename}.npy')
            
            image = (image - image.mean()) / image.std()
            sample = {'image': image, 'label': label, 'sam_feature': sam_feature}
            if self.transform is not None:
                sample = self.transform(sample)
            else:
                image = image / 1.0
                image = torch.FloatTensor(image)
                label = label.astype(np.uint8)
                sample['image'] = image
                sample['label'] = label
            sample['idx'] = idx
            sample['filename'] = filename
        else:
            image_itk = sitk.ReadImage(f'{self._base_dir}/image/{self.split}/{case}')
            image = sitk.GetArrayFromImage(image_itk).squeeze()
            label = sitk.GetArrayFromImage(sitk.ReadImage(f'{self._base_dir}/{self.sup}/{self.split}/{case}')).squeeze()
            image = (image - image.min()) / (image.max() - image.min())
            image = image / 1.0
            label = label / 1.0
            sample = {'image': image, 'label': label, 'idx': idx, 'filename': case.split('.')[0], "spacing": image_itk.GetSpacing()}
        
        return sample
    
def save_best_k_checkpoint(dice_list, dice, k=3):
    if dice < dice_list[-1]:
        return dice_list
    else:
        dice_list_new = dice_list.copy()
        dice_list_new.append(dice)
        dice_list_new = sorted(dice_list_new, reverse=True)
        return dice_list_new[:k]
    
def config():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_path', type=str, default='./data/slice', help='Name of Experiment')
    parser.add_argument('--exp', type=str, default='Fetal_brain', help='experiment_name')
    parser.add_argument('--sup_type', type=str, default='pseudo_label_kmeans', help='supervision type')
    parser.add_argument('--model', type=str, default='unet', help='model_name')
    parser.add_argument('--decoder_upsample', type=int,  default=1, help='whether use upsampling for unet decoder')
    parser.add_argument('--save_model_name', type=str, default='kmeans_feature_kd_region_class_contrastive', help='model_name')
    parser.add_argument('--loss_type_kd', type=str, default='mse', help='model_name')
    parser.add_argument('--num_classes', type=int,  default=2, help='output channel of network')
    parser.add_argument('--max_epoch', type=int, default=200, help='maximum epoch number to train')
    parser.add_argument('--batch_size', type=int, default=32, help='batch_size per gpu')
    parser.add_argument('--deterministic', type=int,  default=1, help='whether use deterministic training')
    parser.add_argument('--base_lr', type=float,  default=0.01,  help='segmentation network learning rate')
    parser.add_argument('--patch_size', type=list,  default=[256, 256], help='patch size of network input')
    parser.add_argument('--seed', type=int,  default=3407, help='random seed')
    parser.add_argument('--cuda_device', type=str,  default="0")
    parser.add_argument('--kd_ratio', type = float, default=0.1)
    parser.add_argument('--class_contrastive', type = float, default=0.01)
    
    return parser.parse_args()



def kl_divergence_loss(logits, target):
    prob = (F.softmax(logits, dim=1) + 1e-6)
    consistency = F.kl_div(prob.log(), target, reduction='none')
    return consistency.mean()


class KLDivergenceLoss(nn.Module):
    def __init__(self, softmax=True):
        super().__init__()
        self.softmax = softmax
    
    def forward(self, inputs, targets):
        if self.softmax:
            inputs = (F.softmax(inputs, dim=1) + 1e-6)            
        loss = F.kl_div(inputs.log(), targets, reduction='none')
        
        return loss.mean()


class Consine_Similarity_Loss(nn.Module):
    def __init__(self, weights=None):
        super().__init__()
        self.weights = weights

    def forward(self, inputs, targets):
        similarity = F.cosine_similarity(inputs, targets, dim=1)
        if self.weights is None:
            loss = 1 - torch.mean(similarity)
        return loss


def get_kd_loss_function(criterion):
    if criterion == "mse":
        kd_loss = MSELoss()
    elif criterion == "KL":
        kd_loss = KLDivergenceLoss(softmax=True)
    elif criterion == "Cosine_Similarity":
        kd_loss = Consine_Similarity_Loss(weights=None)
        
    return kd_loss

def get_feature_fg_bg(prediction, feature):
    B, num_class = prediction.shape[:2]
    num_channels = feature.shape[1]
    feature_flatten = feature.view(B, num_channels, -1)                     # B, D, H*W
    prediction_flatten = prediction.view(B, num_class, -1)                  # B, C, H*W
    feature_fg = (feature_flatten * prediction_flatten[:,1].unsqueeze(1)).sum(dim=-1) / (prediction_flatten[:,1].sum(dim=-1, keepdim=True) + 1e-6)
    feature_bg = (feature_flatten * prediction_flatten[:,0].unsqueeze(1)).sum(dim=-1) / (prediction_flatten[:,0].sum(dim=-1, keepdim=True) + 1e-6)
    feature_fg = F.normalize(feature_fg, dim=1)
    feature_bg = F.normalize(feature_bg, dim=1)

    return feature_fg, feature_bg


def get_class_contrastive_loss(prediction, feature_teacher, feature_student, temperature=0.07):
    feature_teacher_fg, feature_teacher_bg = get_feature_fg_bg(prediction, feature_teacher)
    feature_student_fg, feature_student_bg = get_feature_fg_bg(prediction, feature_student)

    pos_sim = torch.mm(feature_teacher_fg, feature_student_fg.T) / temperature               # Positive similarity
    neg_sim_tfg_sbg = torch.mm(feature_teacher_fg, feature_student_bg.T) / temperature       # Teacher FG and Student BG
    neg_sim_tbg_sfg = torch.mm(feature_teacher_bg, feature_student_fg.T) / temperature       # Teacher FG and Student BG
    neg_sim_sfg_sbg = torch.mm(feature_student_fg, feature_student_bg.T) / temperature       # Teacher FG and Student BG
    
    labels = torch.eye(feature_student.shape[0], device=feature_student.device)
    combined_sim = torch.cat([pos_sim, neg_sim_tfg_sbg, neg_sim_tbg_sfg, neg_sim_sfg_sbg], dim=1)
    combined_labels = torch.cat([labels, torch.zeros_like(neg_sim_tfg_sbg), torch.zeros_like(neg_sim_tbg_sfg), torch.zeros_like(neg_sim_sfg_sbg)], dim=1)
    
    loss = F.cross_entropy(combined_sim, combined_labels.argmax(dim=1))

    return loss


def train(args, snapshot_path):
    base_lr = args.base_lr
    num_classes = args.num_classes
    batch_size = args.batch_size
    
    if not args.decoder_upsample:
        model = net_factory(net_type=args.model, in_chns=1, class_num=num_classes, bilinear_decoder=False)
    else:
        model = net_factory(net_type=args.model, in_chns=1, class_num=num_classes, bilinear_decoder=True)
    model.train()
    
    db_train = BaseDatasets_fetal(base_dir=args.root_path, split="train", 
                                  transform=transforms.Compose([RandomGenerator(args.patch_size)]), 
                                  sup=args.sup_type)
    db_val = BaseDatasets_fetal(base_dir=args.root_path, split="valid")

    g = torch.Generator()
    g.manual_seed(args.seed)
    trainloader = DataLoader(db_train, batch_size=batch_size, shuffle=True,
                             num_workers=8, pin_memory=True, worker_init_fn=seed_worker, drop_last=True, generator=g)
    valloader = DataLoader(db_val, batch_size=1, shuffle=False, num_workers=1)
    
    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
    grad_scaler = GradScaler()
    ce_loss = CELoss()
    dice_loss = losses.DiceLoss(num_classes)
    kd_loss = get_kd_loss_function(args.loss_type_kd)

    writer = SummaryWriter(snapshot_path + '/log')
    logging.info("{} iterations per epoch".format(len(trainloader)))

    iter_num = 0
    max_iterations = args.max_epoch * len(trainloader)
    best_mean_dice, best_mean_dice_sort = [0, 0, 0], [0, 0, 0]
    best_iter, best_iter_sort = 0, 0
    iterator = tqdm(range(args.max_epoch), ncols=70)
    
    for epoch_num in iterator:
        running_loss_total, running_loss_sup, running_loss_kd, running_loss_class_contrastive = 0, 0, 0, 0
        for i_batch, sampled_batch in enumerate(trainloader):
            with autocast("cuda", enabled=True):
                volume_batch, label_batch, teacher_embedding = sampled_batch['image'], sampled_batch['label'], sampled_batch['sam_feature']
                volume_batch, label_batch, teacher_embedding = volume_batch.cuda(), label_batch.cuda(), teacher_embedding.cuda().squeeze(1)

                feature_embedding, outputs = model(volume_batch, kd=True)
                student_embedding = feature_embedding[-1]
                outputs_soft = torch.softmax(outputs, dim=1)
                
                """pseudo-label KD"""
                loss_ce = ce_loss(outputs, label_batch.unsqueeze(1).long())
                loss_dice = dice_loss(outputs_soft, label_batch.unsqueeze(1))
                loss_sup = 0.5 * (loss_ce + loss_dice)

                """feature KD"""
                B = volume_batch.shape[0]
                n_embedding = student_embedding.shape[1]
                teacher_embedding = F.interpolate(teacher_embedding, size=(16,16), mode='bilinear')
                outputs_soft_downsample = F.interpolate(outputs_soft[:,1].unsqueeze(1), size=(16,16), mode='bilinear')
                outputs_soft_downsample = outputs_soft_downsample.view(B, 1, -1)

                student_embedding_region = student_embedding.view(B, n_embedding, -1)
                student_embedding_region = student_embedding_region * outputs_soft_downsample

                teacher_embedding_region = teacher_embedding.view(B, n_embedding, -1)
                teacher_embedding_region = teacher_embedding_region * outputs_soft_downsample

                loss_kd = kd_loss(student_embedding_region, teacher_embedding_region)

                """contrastive KD"""
                outputs_soft_downsample = F.interpolate(outputs_soft, size=(16,16), mode='bilinear')
                loss_class_contrastive = get_class_contrastive_loss(outputs_soft_downsample, teacher_embedding, student_embedding)
                loss = loss_sup + args.kd_ratio * loss_kd + args.class_contrastive * loss_class_contrastive
                
                grad_scaler.scale(loss).backward()
                grad_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 12)
                grad_scaler.step(optimizer)
                grad_scaler.update()
                    

            lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_

            iter_num = iter_num + 1
            running_loss_total += loss.item()
            running_loss_sup += loss_sup.item()
            running_loss_kd += (args.kd_ratio * loss_kd).item()
            running_loss_class_contrastive += (args.class_contrastive * loss_class_contrastive).item()
            logging.info('iteration %d : loss : %f, loss_sup: %f, loss_kd: %f, loss_class_contrastive_self_mean: %f' % (iter_num, loss.item(), loss_sup.item(), loss_kd.item(), loss_class_contrastive.item()))
            
            if iter_num > 0 and iter_num % 200 == 0:
                model.eval()
                metric_list_dice = []
                for i_batch, sampled_batch in enumerate(valloader):
                    metric_i = test_single_volume(sampled_batch["image"], sampled_batch["label"], model, classes=num_classes)
                    metric_list_dice.append(metric_i[0] * 100.0)
                metric_list_dice_sort = sorted(metric_list_dice)[1:-1]
                mean_dice = np.mean(np.array(metric_list_dice), axis=0)
                writer.add_scalar('info/val_mean_dice', mean_dice, iter_num)                
                best_mean_dice = save_best_k_checkpoint(best_mean_dice, mean_dice)
                print(best_mean_dice)

                if mean_dice >= best_mean_dice[-1]:
                    best_iter = iter_num
                    torch.save(model.state_dict(), os.path.join(snapshot_path, '{}_best_model_{}.pth'.format(args.model, mean_dice)))
                    logging.info('Best performance on valid set')
                    logging.info('iteration %d : best mean_dice : %f' % (iter_num, mean_dice))
                logging.info('iteration %d : mean_dice : %f' % (iter_num, mean_dice))

                mean_dice_sort = np.mean(np.array(metric_list_dice_sort), axis=0)
                writer.add_scalar('info/val_mean_dice_sort', mean_dice_sort, iter_num)                
                best_mean_dice_sort = save_best_k_checkpoint(best_mean_dice_sort, mean_dice_sort)
                print(best_mean_dice_sort)

                if mean_dice_sort >= best_mean_dice_sort[-1]:
                    best_iter_sort = iter_num
                    torch.save(model.state_dict(), os.path.join(snapshot_path, '{}_best_model_sort_{}.pth'.format(args.model, mean_dice_sort)))
                    logging.info('Best performance on valid set (sorted)')
                    logging.info('iteration %d : best mean_dice_sort : %f' % (iter_num, mean_dice_sort))
                logging.info('iteration %d : mean_dice_sort : %f' % (iter_num, mean_dice_sort))
                model.train()

            if iter_num >= max_iterations:
                break
        if (iter_num >= max_iterations) or ((iter_num - max(best_iter, best_iter_sort)) > 3000):
            iterator.close()
            break
        
        writer.add_scalar('info/lr', lr_, iter_num)
        writer.add_scalar('info/total_loss', running_loss_total/len(trainloader), iter_num)
        writer.add_scalar('info/loss_sup', running_loss_sup/len(trainloader), iter_num)
        writer.add_scalar('info/loss_kd', running_loss_kd/len(trainloader), iter_num)
        writer.add_scalar('info/loss_class_contrastive', running_loss_class_contrastive/len(trainloader), iter_num)
        
    writer.close()
    return "Training Finished!"

if __name__ == "__main__":
    args = config()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_device
    kd_ratio = str(args.kd_ratio)
    class_contrastive = str(args.class_contrastive)
    if args.decoder_upsample:
        args.save_model_name = f'{args.save_model_name}_{args.loss_type_kd}_Upsample_{kd_ratio}_{class_contrastive}'
    else:
        args.save_model_name = f'{args.save_model_name}_{args.loss_type_kd}_ConvTrans_{kd_ratio}_{class_contrastive}'
        
    
    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    os.environ['PYTHONHASHSEED'] = str(args.seed)
    
    snapshot_path = "./results/{}/{}".format(args.exp, args.save_model_name)
    if not os.path.exists(snapshot_path):
        os.makedirs(snapshot_path)
    
    logging.basicConfig(filename=snapshot_path+"/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    
    train(args, snapshot_path)