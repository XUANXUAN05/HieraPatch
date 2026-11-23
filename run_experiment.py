import torch
import torchvision.models as models
from torch.utils.data import Dataset , DataLoader, random_split
from torchvision import transforms
import os
import numpy as np
import json
import pickle
from datetime import datetime
from PIL import Image
from two_stage import EnhancedTwoStageSimpleNet
#from datasets.bottle_dataset import BottleDataset, PatchFeatureExtractor
from datasets.mvtecall import MVTecDataset, create_mvtec_dataloaders, PatchFeatureExtractor
from common import *
from mvtec_hierarchy_builder import MVTecHierarchyBuilder

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np
import metrics
STAGE2_WARMUP_USE_MEMORY = False
USE_MEMORY_LOCALIZATION = True
MEMORY_FUSION_WEIGHT = 0.30
MEMORY_MAX_PATCHES = 20000

from contextlib import contextmanager
import random

@contextmanager
def preserve_rng_state():
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()

    if torch.cuda.is_available():
        cuda_states = torch.cuda.get_rng_state_all()
    else:
        cuda_states = None

    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)

        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def plot_confusion_matrix(cm, class_names, category, save_path=None):
    plt.figure(figsize=(10, 8))

    cm_percentage = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f'{int(cm[i, j])}\n({cm_percentage[i, j]:.1f}%)'

    sns.heatmap(cm_percentage, annot=annot, fmt='', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Percentage (%)'})

    plt.title(f'Confusion Matrix - {category}', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"混淆矩阵已保存到: {save_path}")

    plt.close()


def set_global_seed(seed: int = 2025):
    import os, random, numpy as np, torch
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_safe_device(preferred_device='cuda:1'):

    if not torch.cuda.is_available():
        print("CUDA 不可用，使用 CPU")
        return torch.device('cpu')

    gpu_count = torch.cuda.device_count()

    if preferred_device.startswith('cuda:'):
        try:
            device_id = int(preferred_device.split(':')[1])
            if 0 <= device_id < gpu_count:
                target_device = torch.device(preferred_device)
            else:
                print(f"设备 {preferred_device} 不存在，使用 cuda:0")
                target_device = torch.device('cuda:0')
        except (ValueError, IndexError):
            print(f"无效的设备格式 {preferred_device}，使用 cuda:0")
            target_device = torch.device('cuda:0')
    else:
        target_device = torch.device('cuda:0')

    try:
        test_tensor = torch.randn(2, 2).to(target_device)
        del test_tensor
        torch.cuda.empty_cache()
        return target_device
    except RuntimeError as e:
        print(f"设备 {target_device} 不可用: {e}")
        print("回退到 CPU")
        return torch.device('cpu')

def get_backbone(model_name="resnet18"):
    if model_name == "resnet18":
        model = models.resnet18(pretrained=True)
        model = torch.nn.Sequential(*list(model.children())[:-2])
    elif model_name == "resnet50":
        model = models.resnet50(pretrained=True)
        model = torch.nn.Sequential(*list(model.children())[:-2])
    elif model_name == "wide_resnet50":
        model = models.wide_resnet50_2(pretrained=True)
        model = torch.nn.Sequential(*list(model.children())[:-2])
    elif model_name == "resnet101":
        model = models.resnet101(pretrained=True)
        model = torch.nn.Sequential(*list(model.children())[:-2])
    elif model_name == "efficientnet_b4":
        from torchvision.models import efficientnet_b4
        model = efficientnet_b4(pretrained=True)
        model = torch.nn.Sequential(*list(model.children())[:-1])
    else:
        raise ValueError(f"Unsupported model {model_name}")
    return model

def analyze_data_distribution(data_dir, categories='all'):

    if categories == 'all':
        from mvtecall import MVTEC_CATEGORIES
        categories = MVTEC_CATEGORIES
    elif isinstance(categories, str):
        categories = [categories]

    total_stats = {
        'train_normal': 0,
        'test_normal': 0,
        'total_defects': 0,
        'defect_counts': {},
        'category_stats': {}
    }

    for category in categories:
        category_path = os.path.join(data_dir, category)
        if not os.path.exists(category_path):
            print(f" 类别 {category} 不存在于 {category_path}")
            continue

        train_normal_path = os.path.join(category_path, 'train', 'good')
        if os.path.exists(train_normal_path):
            train_normal_count = len([f for f in os.listdir(train_normal_path)
                                      if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
        else:
            train_normal_count = 0

        test_normal_path = os.path.join(category_path, 'test', 'good')
        if os.path.exists(test_normal_path):
            test_normal_count = len([f for f in os.listdir(test_normal_path)
                                     if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
        else:
            test_normal_count = 0

        test_path = os.path.join(category_path, 'test')
        category_defects = {}
        category_defect_total = 0

        if os.path.exists(test_path):
            for item in os.listdir(test_path):
                item_path = os.path.join(test_path, item)
                if os.path.isdir(item_path) and item != 'good':
                    count = len([f for f in os.listdir(item_path)
                                 if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
                    category_defects[item] = count
                    category_defect_total += count

                    if item not in total_stats['defect_counts']:
                        total_stats['defect_counts'][item] = 0
                    total_stats['defect_counts'][item] += count

        category_stat = {
            'train_normal': train_normal_count,
            'test_normal': test_normal_count,
            'total_defects': category_defect_total,
            'defect_counts': category_defects
        }
        total_stats['category_stats'][category] = category_stat

        total_stats['train_normal'] += train_normal_count
        total_stats['test_normal'] += test_normal_count
        total_stats['total_defects'] += category_defect_total

        print(f"\n{category}:")
        print(f"  train_normal_count: {train_normal_count}")
        print(f"  test_normal_count: {test_normal_count}")
        print(f"  category_defect_total: {category_defect_total}")
        for defect, count in category_defects.items():
            print(f"    {defect}: {count}")

    return total_stats

def create_enhanced_transforms():

    transform_train = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.RandomGrayscale(p=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    transform_test = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    return transform_train, transform_test

def extract_patch_features_for_stage2(stage1_model, data_dir, patch_features_dir, categories='all'):

    os.makedirs(patch_features_dir, exist_ok=True)

    if categories == 'all':
        from datasets.mvtecall import MVTEC_CATEGORIES
        categories = MVTEC_CATEGORIES
    elif isinstance(categories, str):
        categories = [categories]

    all_anomaly_images = []
    all_defect_types = set()

    for category in categories:
        category_path = os.path.join(data_dir, category, 'test')
        if not os.path.exists(category_path):
            print(f"警告: 类别 {category} 测试路径不存在: {category_path}")
            continue
        category_images = 0

        for item in os.listdir(category_path):
            item_path = os.path.join(category_path, item)
            if os.path.isdir(item_path) and item != 'good':
                all_defect_types.add(item)
                item_images = 0

                for img_name in sorted(os.listdir(item_path)):
                    if img_name.lower().endswith(('.jpg', '.png', '.jpeg')):
                        image_info = {
                            'image_path': os.path.join(item_path, img_name),
                            'category': category,
                            'defect_type': item,
                            'defect_idx': len(all_defect_types) - 1
                        }
                        all_anomaly_images.append(image_info)
                        item_images += 1
                        category_images += 1

    if not all_anomaly_images:

        return 0

    defect_types_list = sorted(list(all_defect_types))
    defect_to_idx = {defect: idx for idx, defect in enumerate(defect_types_list)}

    for img_info in all_anomaly_images:
        img_info['defect_idx'] = defect_to_idx[img_info['defect_type']]

    from collections import defaultdict
    images_by_class = defaultdict(list)
    for img_info in all_anomaly_images:
        images_by_class[img_info['defect_type']].append(img_info)

    train_images, val_images, test_images = [], [], []

    for defect_type, images in images_by_class.items():
        images = sorted(images, key=lambda x: x['image_path'])
        n = len(images)

        if n < 3:
            train_images.extend(images)
            print(f"警告：{defect_type} 样本过少({n}个)，全部用于训练")
            continue

        train_end = max(1, int(0.6 * n))
        val_end = max(train_end + 1, int(0.8 * n))

        train_images.extend(images[:train_end])
        val_images.extend(images[train_end:val_end])
        test_images.extend(images[val_end:])


    if len(train_images) == 0:
        return 0

    splits = {
        'train': train_images,
        'val': val_images,
        'test': test_images
    }

    total_patch_count = 0

    for split_name, image_list in splits.items():
        if len(image_list) == 0:
            continue

        patch_data = []

        try:

            batch_size = 8
            for i in range(0, len(image_list), batch_size):
                batch_images = image_list[i:i + batch_size]

                split_dataset = create_temp_dataset_for_images(batch_images, data_dir)
                split_loader = DataLoader(split_dataset, batch_size=len(batch_images),shuffle=False, num_workers=0)

                stage1_model.forward_modules.eval()
                if hasattr(stage1_model, 'pre_projection') and stage1_model.pre_proj > 0:
                    stage1_model.pre_projection.eval()
                stage1_model.discriminator.eval()

                with torch.no_grad():
                    for batch_idx, batch in enumerate(split_loader):
                        try:
                            images = batch['image'].to(stage1_model.device)
                            image_paths = batch['image_path']
                            defect_types_batch = batch['defect_type']
                            categories_batch = batch.get('category', ['unknown'] * len(images))

                            anomaly_patches_list, patch_info_list = stage1_model._extract_anomaly_patches(
                                images, return_patch_info=True)

                            for j in range(len(images)):
                                patches = anomaly_patches_list[j]
                                patch_info = patch_info_list[j]
                                defect_type = defect_types_batch[j] if isinstance(defect_types_batch, list) else str(
                                    defect_types_batch[j])
                                category = categories_batch[j] if isinstance(categories_batch, list) else str(
                                    categories_batch[j])

                                if len(patches) == 0:
                                    print(f"  图像 {image_paths[j]} 未提取到异常patch")
                                    continue

                                patch_item = {
                                    'image_path': image_paths[j] if isinstance(image_paths, list) else str(
                                        image_paths[j]),
                                    'category': category,
                                    'defect_type': defect_type,
                                    'defect_idx': defect_to_idx[defect_type],
                                    'patch_features': patches.cpu().numpy(),
                                    'anomaly_score': np.mean(patch_info.get('selected_scores', [0.9])),
                                    'num_patches': len(patches),
                                    'split': split_name
                                }

                                patch_data.append(patch_item)

                            del images, anomaly_patches_list
                            torch.cuda.empty_cache()

                        except Exception as batch_e:
                            print(f"    处理批次时出错: {batch_e}")
                            continue

            if len(patch_data) > 0:
                output_file = os.path.join(patch_features_dir, f'{split_name}_patch_features.pkl')

                os.makedirs(os.path.dirname(output_file), exist_ok=True)

                with open(output_file, 'wb') as f:
                    pickle.dump(patch_data, f)

                total_patch_count += len(patch_data)

                split_defect_counts = defaultdict(int)
                split_category_counts = defaultdict(int)
                for item in patch_data:
                    split_defect_counts[item['defect_type']] += 1
                    split_category_counts[item['category']] += 1
            else:
                print(f" {split_name} 集合未提取到任何有效patch")

        except Exception as e:
            print(f"处理 {split_name} 集合时发生错误: {e}")
            import traceback
            traceback.print_exc()
            continue

    print(f"Total extracted patch samples: {total_patch_count}")

    for split_name in ['train', 'val', 'test']:
        output_file = os.path.join(patch_features_dir, f'{split_name}_patch_features.pkl')
        if os.path.exists(output_file):
            try:
                with open(output_file, 'rb') as f:
                    data = pickle.load(f)
                print(f"{split_name}_patch_features.pkl contains {len(data)} samples")
            except Exception as e:
                print(f"验证失败: {output_file} - {e}")
        else:
            print(f"文件不存在: {output_file}")

    return total_patch_count

def create_temp_dataset_for_images(image_list, data_dir):

    from torchvision import transforms

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    class TempImageDataset(Dataset):
        def __init__(self, image_list, transform=None):
            self.image_list = image_list
            self.transform = transform

        def __len__(self):
            return len(self.image_list)

        def __getitem__(self, idx):
            img_info = self.image_list[idx]

            try:
                image = Image.open(img_info['image_path']).convert('RGB')
            except Exception as e:
                print(f"Error loading image {img_info['image_path']}: {e}")
                image = Image.new('RGB', (224, 224), color='white')

            if self.transform:
                image = self.transform(image)

            return {
                'image': image,
                'image_path': img_info['image_path'],
                'category': img_info['category'],
                'defect_type': img_info['defect_type'],
                'defect_idx': img_info['defect_idx']
            }

    return TempImageDataset(image_list, transform)

def save_experiment_results(results, save_path="./models/experiment_results.json"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    def convert_types(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: convert_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_types(v) for v in obj]
        return obj

    results_serializable = convert_types(results)
    results_serializable['timestamp'] = datetime.now().isoformat()

    with open(save_path, 'w') as f:
        json.dump(results_serializable, f, indent=2)

    print(f"Experiment results saved to: {save_path}")

def _normalize_segmentation_maps(segmentations,  mode="none",eps=1e-8):

    seg = np.asarray(segmentations, dtype=np.float32)

    # [N, 1, H, W] -> [N, H, W]
    if seg.ndim == 4 and seg.shape[1] == 1:
        seg = seg[:, 0]

    # [N, H, W, 1] -> [N, H, W]
    if seg.ndim == 4 and seg.shape[-1] == 1:
        seg = seg[..., 0]

    if seg.ndim != 3:
        raise ValueError(f"segmentations should be [N,H,W], but got shape {seg.shape}")

    if mode == "none":
        return seg

    elif mode == "global":
        min_v = seg.min()
        max_v = seg.max()
        return (seg - min_v) / (max_v - min_v + eps)

    elif mode == "per_image":
        flat = seg.reshape(seg.shape[0], -1)
        min_v = flat.min(axis=1).reshape(-1, 1, 1)
        max_v = flat.max(axis=1).reshape(-1, 1, 1)
        return (seg - min_v) / (max_v - min_v + eps)

    else:
        raise ValueError(f"Unsupported normalize mode: {mode}")


def _prepare_masks(masks_gt):

    masks = np.asarray(masks_gt)

    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]

    if masks.ndim == 4 and masks.shape[-1] == 1:
        masks = masks[..., 0]

    if masks.ndim != 3:
        raise ValueError(f"masks should be [N,H,W], but got shape {masks.shape}")

    masks = (masks > 0).astype(np.uint8)

    return masks

class MemoryLocalizationBranch:

    def __init__(
        self,
        device,
        max_memory_patches=20000,
        query_chunk_size=1024,
        random_seed=42
    ):
        import torch
        import torchvision.models as models

        self.device = device
        self.max_memory_patches = max_memory_patches
        self.query_chunk_size = query_chunk_size
        self.random_seed = random_seed

        self.backbone = models.resnet18(pretrained=True).to(device)
        self.backbone.eval()

        for p in self.backbone.parameters():
            p.requires_grad = False

        self.memory_bank = None

    def _extract_feature_map(self, images):

        import torch
        import torch.nn.functional as F

        x = self.backbone.conv1(images)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x1 = self.backbone.layer1(x)
        x2 = self.backbone.layer2(x1)  # [B,128,28,28]
        x3 = self.backbone.layer3(x2)  # [B,256,14,14]

        x3_up = F.interpolate(
            x3,
            size=x2.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        feat = torch.cat([x2, x3_up], dim=1)  # [B,384,28,28]

        # channel-wise L2 normalize
        feat = F.normalize(feat, p=2, dim=1)

        return feat

    def _feature_map_to_patches(self, feat):
        """
        [B,C,H,W] -> [B*H*W,C]
        """
        import torch

        b, c, h, w = feat.shape
        patches = feat.permute(0, 2, 3, 1).reshape(-1, c)
        patches = torch.nn.functional.normalize(patches, p=2, dim=1)
        return patches

    def build_memory_bank(self, train_loader):

        import torch
        all_patches = []
        self.backbone.eval()
        with torch.no_grad():
            for batch_idx, batch in enumerate(train_loader):
                images = batch["image"].to(torch.float).to(self.device)

                feat = self._extract_feature_map(images)
                patches = self._feature_map_to_patches(feat)

                all_patches.append(patches.cpu())

        memory_bank = torch.cat(all_patches, dim=0)

        if memory_bank.shape[0] > self.max_memory_patches:
            generator = torch.Generator()
            generator.manual_seed(self.random_seed)

            indices = torch.randperm(
                memory_bank.shape[0],
                generator=generator
            )[:self.max_memory_patches]

            memory_bank = memory_bank[indices]

        self.memory_bank = memory_bank.to(self.device)

        return self.memory_bank

    def compute_memory_maps(self, test_loader, output_size=(224, 224)):

        import torch
        import torch.nn.functional as F
        import numpy as np

        if self.memory_bank is None:
            raise RuntimeError("Memory bank is empty. Call build_memory_bank() first.")

        memory_maps = []
        self.backbone.eval()
        with torch.no_grad():
            for batch_idx, batch in enumerate(test_loader):
                images = batch["image"].to(torch.float).to(self.device)

                feat = self._extract_feature_map(images)
                b, c, h, w = feat.shape

                query = self._feature_map_to_patches(feat)  # [B*H*W,C]

                min_dists = []

                for start in range(0, query.shape[0], self.query_chunk_size):
                    end = min(start + self.query_chunk_size, query.shape[0])
                    q = query[start:end]

                    # [chunk, memory_size]
                    dists = torch.cdist(q, self.memory_bank)

                    # 每个 query patch 到 normal memory 的最近距离
                    min_dist = dists.min(dim=1)[0]
                    min_dists.append(min_dist)

                min_dists = torch.cat(min_dists, dim=0)

                amap = min_dists.reshape(b, h, w).unsqueeze(1)

                amap_up = F.interpolate(
                    amap,
                    size=output_size,
                    mode="bilinear",
                    align_corners=False
                )

                memory_maps.append(amap_up[:, 0].cpu().numpy())

        memory_maps = np.concatenate(memory_maps, axis=0).astype(np.float32)

        return memory_maps
def fuse_simplenet_and_memory_maps(simplenet_maps, memory_maps, memory_weight=0.10, eps=1e-8):

    import numpy as np

    raw = _normalize_segmentation_maps(simplenet_maps, mode="global")
    mem = _normalize_segmentation_maps(memory_maps, mode="global")

    if raw.shape != mem.shape:
        raise ValueError(f"raw map shape {raw.shape} != memory map shape {mem.shape}")

    fused = (1.0 - memory_weight) * raw + memory_weight * mem

    min_v = fused.min()
    max_v = fused.max()

    if max_v - min_v < eps:
        return fused.astype(np.float32)

    fused = (fused - min_v) / (max_v - min_v + eps)

    return fused.astype(np.float32)

def evaluate_stage1_final_performance(model,train_loader,test_loader,device,use_memory_localization=True,memory_weight=0.10):

    scores, segmentations, _, labels_gt, masks_gt = model.predict(test_loader)

    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    labels_gt = np.asarray(labels_gt).astype(int).reshape(-1)

    if len(np.unique(labels_gt)) > 1:
        image_auroc = metrics.compute_imagewise_retrieval_metrics(
            scores,
            labels_gt
        )["auroc"]
    else:
        image_auroc = 0.0

    if masks_gt is None or len(masks_gt) == 0:
        pixel_auroc = -1.0
        aupro = -1.0
    else:
        seg_raw = _normalize_segmentation_maps(segmentations, mode="none")
        masks = _prepare_masks(masks_gt)

        seg_base = _normalize_segmentation_maps(seg_raw, mode="global")

        if use_memory_localization:
            with preserve_rng_state():
                memory_branch = MemoryLocalizationBranch(
                    device=device,
                    max_memory_patches=MEMORY_MAX_PATCHES,
                    query_chunk_size=1024,
                    random_seed=42
                )

                memory_branch.build_memory_bank(train_loader)

                memory_maps = memory_branch.compute_memory_maps(
                    test_loader,
                    output_size=seg_raw.shape[-2:]
                )

                del memory_branch
                torch.cuda.empty_cache()

            seg_maps = fuse_simplenet_and_memory_maps(
                seg_base,
                memory_maps,
                memory_weight=memory_weight
            )
        else:
            memory_maps = None
            seg_maps = seg_base

        if seg_maps.shape != masks.shape:
            raise ValueError(
                f"Shape mismatch before metric calculation: "
                f"seg_maps {seg_maps.shape}, masks {masks.shape}"
            )

        if np.isnan(seg_maps).any() or np.isinf(seg_maps).any():
            raise ValueError("seg_maps contains NaN or Inf.")


        pixel_scores = metrics.compute_pixelwise_retrieval_metrics(
            seg_maps,
            masks
        )
        pixel_auroc = float(pixel_scores["auroc"])

        aupro = metrics.compute_pro(
            masks,
            seg_maps
        )
        aupro = float(aupro)

    return {
        "image_auroc": float(image_auroc),
        "pixel_auroc": float(pixel_auroc),
        "aupro": float(aupro),
    }

def run_single_category_experiment(category, data_dir, device, base_patch_dir="./patch_features_check"):

    class SimplePatchDataset(Dataset):
        def __init__(self, data, defect_to_idx):
            self.data = data
            self.defect_to_idx = defect_to_idx

        def __len__(self):
            return len(self.data)

        def __getitem__(self, idx):
            item = self.data[idx]
            patch_features = torch.tensor(item['patch_features'], dtype=torch.float32)
            defect_type = item['defect_type']
            label = torch.tensor(self.defect_to_idx[defect_type], dtype=torch.long)

            return {
                'patch_features': patch_features,
                'label': label,
                'defect_type': defect_type
            }

    set_global_seed(42)
    patch_features_dir = os.path.join(base_patch_dir, category)

    data_stats = analyze_data_distribution(data_dir, category)

    backbone = get_backbone("resnet18")
    model = EnhancedTwoStageSimpleNet(device)

    category_path = os.path.join(data_dir, category, 'test')
    defect_types = []
    if os.path.exists(category_path):
        for item in os.listdir(category_path):
            item_path = os.path.join(category_path, item)
            if os.path.isdir(item_path) and item != 'good':
                defect_types.append(item)

    defect_types = sorted(defect_types)

    if not defect_types:
        print(f"错误: 类别 {category} 没有找到缺陷类型")
        return {'category': category, 'error': 'No defect types found'}

    use_hierarchical = True
    results = {
        'category': category,
        'defect_types': defect_types,
        'data_stats': data_stats,
        'use_hierarchical': use_hierarchical,
        'stage1_success': False,
        'stage2_success': False
    }
    meta_epochs = 40
    batch_size = 8
    stage2_epochs = 60
    stage2_lr = 0.0001

    try:
        model.load(
            backbone=backbone,
            layers_to_extract_from=['4', '5'],
            device=device,
            input_shape=(3, 224, 224),
            pretrain_embed_dimension=1536,
            target_embed_dimension=1536,
            defect_classes=defect_types,
            category=category,
            patchsize=3,
            patchstride=1,
            meta_epochs=meta_epochs,
            gan_epochs=4,

            stage2_architecture="enhanced_mlp",
            stage2_hidden=256,
            stage2_layers=4,
            stage2_epochs=stage2_epochs,
            stage2_lr=stage2_lr,
            stage2_use_attention=False,
            stage2_use_residual=False,
            stage2_use_focal_loss=True,
            stage2_focal_gamma=2.0,
            stage2_use_label_smoothing=False,
            stage2_label_smoothing=0.1,
            stage2_scheduler_type="step",
            stage2_weight_decay=1e-3,
            stage2_gradient_clip=1.0,
            stage2_temperature=1.5,
            anomaly_patch_threshold=0.4,
            max_patches_per_image=32,

            use_fixed_threshold=False,
            use_feature_augmentation=True,
            feature_noise_std=0.01,
            feature_dropout_prob=0.1,
            use_hierarchical=True
        )

        model.set_model_dir("./models", f"{category}_two_stage")

        transform_train, transform_test = create_enhanced_transforms()

        dataloaders, datasets = create_mvtec_dataloaders(
            data_dir=data_dir,
            categories=[category],
            batch_size=batch_size,
            transform=transform_test,
            patch_features_dir=None,
            num_workers=0
        )
        print(f"\n=== {category} - Stage 1: Anomaly Detection Training ===")
        stage1_results = model.train_stage1(
            dataloaders['stage1_train'],
            dataloaders['stage1_test'],
        )
        print(f"{category} Stage 1 training completed")

        with torch.no_grad():
            _ = model.predict(dataloaders['stage1_test'])

        model.forward_modules.eval()

        if hasattr(model, 'pre_projection') and model.pre_proj > 0:
            model.pre_projection.eval()

        model.discriminator.eval()
        torch.cuda.empty_cache()

        print(f"\n=== {category} - Patch Feature Extraction ===")
        patch_count = extract_patch_features_for_stage2(model, data_dir, patch_features_dir, [category])

        results['patch_features_count'] = patch_count

        if patch_count > 0:
            print(f"\n=== {category} - Stage 2: Defect Classification Training ===")

            try:
                stage2_dataloaders, stage2_datasets = create_mvtec_dataloaders(
                    data_dir=data_dir,
                    categories=[category],
                    batch_size=max(2, batch_size // 2),
                    transform=None,
                    patch_features_dir=patch_features_dir,
                    num_workers=0
                )

                has_train = 'stage2_train' in stage2_dataloaders and 'stage2_train' in stage2_datasets and len(
                    stage2_datasets['stage2_train']) > 0
                has_val = 'stage2_val' in stage2_dataloaders and 'stage2_val' in stage2_datasets and len(
                    stage2_datasets['stage2_val']) > 0
                has_test = 'stage2_test' in stage2_dataloaders and 'stage2_test' in stage2_datasets and len(
                    stage2_datasets['stage2_test']) > 0

                print(
                    f"[Stage2] Dataset sizes - "
                    f"Train: {len(stage2_datasets['stage2_train']) if has_train else 0}, "
                    f"Val: {len(stage2_datasets['stage2_val']) if has_val else 0}, "
                    f"Test: {len(stage2_datasets['stage2_test']) if has_test else 0}"
                )
                if has_train:
                    stage2_train_loader = stage2_dataloaders['stage2_train']
                    stage2_val_loader = stage2_dataloaders.get('stage2_val', None)
                    stage2_test_loader = stage2_dataloaders.get('stage2_test', None)

                    best_val_acc = model.train_stage2_with_hard_mining(
                        stage2_train_loader,
                        stage2_val_loader,
                        stage2_test_loader,
                    )

                    results['best_validation_accuracy'] = best_val_acc

                    if stage2_test_loader:
                        test_acc = model._validate_stage2_patches(stage2_test_loader)
                        print(f"{category} Accuracy: {test_acc:.2f}%")
                        results['stage2_accuracy'] = test_acc
                        results['stage2_success'] = True

                        detailed_metrics = model.calculate_stage2_metrics(stage2_test_loader)
                        results['stage2_macro_f1'] = detailed_metrics['f1_score']
                        results['stage2_precision'] = detailed_metrics['precision']
                        results['stage2_recall'] = detailed_metrics['recall']
                        results['stage2_confusion_matrix'] = detailed_metrics['confusion_matrix']
                        results['stage2_per_class_f1'] = detailed_metrics['per_class_f1']

                        stage2_result_backup = {
                            'stage2_success': results.get('stage2_success', False),
                            'stage2_accuracy': results.get('stage2_accuracy', None),
                            'stage2_macro_f1': results.get('stage2_macro_f1', None),
                            'stage2_precision': results.get('stage2_precision', None),
                            'stage2_recall': results.get('stage2_recall', None),
                            'stage2_confusion_matrix': results.get('stage2_confusion_matrix', None),
                            'stage2_per_class_f1': results.get('stage2_per_class_f1', None),
                            'best_validation_accuracy': results.get('best_validation_accuracy', None),
                            'final_validation_accuracy': results.get('final_validation_accuracy', None),
                        }


                        print(f"{category} Macro F1: {detailed_metrics['f1_score']:.2f}%")
                        print(f"{category} Precision: {detailed_metrics['precision']:.2f}%")
                        print(f"{category} Recall: {detailed_metrics['recall']:.2f}%")

                        if stage2_val_loader:
                            final_val_acc = model._validate_stage2_patches(stage2_val_loader)
                            results['final_validation_accuracy'] = final_val_acc

                    elif stage2_val_loader:
                        test_acc = model._validate_stage2_patches(stage2_val_loader)
                        print(f"{category} 使用验证集测试准确率: {test_acc:.2f}%")
                        results['stage2_accuracy'] = test_acc
                        results['final_validation_accuracy'] = test_acc
                        results['stage2_success'] = True
                    else:
                        train_acc = model._validate_stage2_patches(stage2_train_loader)
                        print(f"{category} 训练集准确率: {train_acc:.2f}%")
                        results['stage2_train_accuracy'] = train_acc
                        results['stage2_success'] = True

                else:
                    print(f"{category} Stage2训练数据集为空，无法进行训练")
                    #diagnose_patch_features_issue(patch_features_dir, category)
            except Exception as stage2_error:
                print(f"{category} Stage2 训练失败: {stage2_error}")
                import traceback
                traceback.print_exc()
        else:
            print(f"{category} 未提取到patch特征，跳过Stage2")

    except Exception as e:
        print(f"{category} 实验过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        results['error'] = str(e)


    try:
        stage1_metrics = evaluate_stage1_final_performance(
            model,
            dataloaders['stage1_train'],
            dataloaders['stage1_test'],
            device,
            use_memory_localization=USE_MEMORY_LOCALIZATION,
            memory_weight=MEMORY_FUSION_WEIGHT
        )

        results['stage1_auroc'] = stage1_metrics['image_auroc']
        results['stage1_pixel_auroc'] = stage1_metrics['pixel_auroc']
        results['stage1_aupro'] = stage1_metrics['aupro']
        results['stage1_success'] = True

    except Exception as metric_error:
        results['stage1_metric_error'] = str(metric_error)

    for k, v in stage2_result_backup.items():
        if v is not None:
            results[k] = v


    return results

def run_all_categories_individually():

    print("=" * 80)
    print("MVTec 15个类别分别训练测试实验")
    print("=" * 80)

    data_dir = "/home/zhangxx/datasets/MVTecAD"
    #data_dir = "/home/zhangxuanxuan/industry/dataset/MVTecAD"
    device = get_safe_device('cuda:1')

    from datasets.mvtecall import MVTEC_CATEGORIES
    categories = MVTEC_CATEGORIES

    individual_results = {}

    overall_stats = {
        'total_categories': len(categories),
        'successful_stage1': 0,
        'successful_stage2': 0,
        'stage1_aurocs': [],
        'stage1_pixel_aurocs': [],
        'stage1_aupros': [],
        'stage2_accuracies': [],
        'stage2_macro_f1s': [],
        'stage2_precisions': [],
        'stage2_recalls': [],
        'failed_categories': []
    }

    for i, category in enumerate(categories):
        print(f"\n进度: {i + 1}/{len(categories)} - 正在处理 {category}")

        try:
            category_result = run_single_category_experiment(
                category=category,
                data_dir=data_dir,
                device=device,
                base_patch_dir="./patch_features_check"
            )

            individual_results[category] = category_result

            if category_result.get('stage1_success', False):
                overall_stats['successful_stage1'] += 1
                if 'stage1_auroc' in category_result:
                    overall_stats['stage1_aurocs'].append(category_result['stage1_auroc'])

                if 'stage1_pixel_auroc' in category_result and category_result['stage1_pixel_auroc'] >= 0:
                    overall_stats['stage1_pixel_aurocs'].append(category_result['stage1_pixel_auroc'])

                if 'stage1_aupro' in category_result and category_result['stage1_aupro'] >= 0:
                    overall_stats['stage1_aupros'].append(category_result['stage1_aupro'])

            if category_result.get('stage2_success', False):
                overall_stats['successful_stage2'] += 1
                if 'stage2_accuracy' in category_result:
                    overall_stats['stage2_accuracies'].append(category_result['stage2_accuracy'])
                if 'stage2_macro_f1' in category_result:
                    overall_stats['stage2_macro_f1s'].append(category_result['stage2_macro_f1'])
                if 'stage2_precision' in category_result:
                    overall_stats['stage2_precisions'].append(category_result['stage2_precision'])
                if 'stage2_recall' in category_result:
                    overall_stats['stage2_recalls'].append(category_result['stage2_recall'])

            if 'error' in category_result:
                overall_stats['failed_categories'].append(category)

            print(f"{category} 完成 - Stage1: {'✓' if category_result.get('stage1_success') else '✗'}, "
                  f"Stage2: {'✓' if category_result.get('stage2_success') else '✗'}")

        except Exception as e:
            print(f"{category} 实验失败: {e}")
            overall_stats['failed_categories'].append(category)
            individual_results[category] = {'error': str(e), 'category': category}

    if overall_stats['stage1_aurocs']:
        overall_stats['mean_stage1_auroc'] = np.mean(overall_stats['stage1_aurocs'])
        overall_stats['std_stage1_auroc'] = np.std(overall_stats['stage1_aurocs'])

    if overall_stats['stage1_pixel_aurocs']:
        overall_stats['mean_stage1_pixel_auroc'] = np.mean(overall_stats['stage1_pixel_aurocs'])
        overall_stats['std_stage1_pixel_auroc'] = np.std(overall_stats['stage1_pixel_aurocs'])

    if overall_stats['stage1_aupros']:
        overall_stats['mean_stage1_aupro'] = np.mean(overall_stats['stage1_aupros'])
        overall_stats['std_stage1_aupro'] = np.std(overall_stats['stage1_aupros'])

    if overall_stats['stage2_accuracies']:
        overall_stats['mean_stage2_accuracy'] = np.mean(overall_stats['stage2_accuracies'])
        overall_stats['std_stage2_accuracy'] = np.std(overall_stats['stage2_accuracies'])

    if overall_stats['stage2_macro_f1s']:
        overall_stats['mean_stage2_macro_f1'] = np.mean(overall_stats['stage2_macro_f1s'])
        overall_stats['std_stage2_macro_f1'] = np.std(overall_stats['stage2_macro_f1s'])
    if overall_stats['stage2_precisions']:
        overall_stats['mean_stage2_precision'] = np.mean(overall_stats['stage2_precisions'])
        overall_stats['std_stage2_precision'] = np.std(overall_stats['stage2_precisions'])
    if overall_stats['stage2_recalls']:
        overall_stats['mean_stage2_recall'] = np.mean(overall_stats['stage2_recalls'])
        overall_stats['std_stage2_recall'] = np.std(overall_stats['stage2_recalls'])

    # 输出汇总结果
    print("\n" + "=" * 80)
    print("实验汇总结果")
    print("=" * 80)

    print(f"总类别数: {overall_stats['total_categories']}")
    print(f"Stage1成功: {overall_stats['successful_stage1']}/{overall_stats['total_categories']}")
    print(f"Stage2成功: {overall_stats['successful_stage2']}/{overall_stats['total_categories']}")

    if overall_stats['stage1_aurocs']:
        print(f"Stage1 平均I-AUROC: {overall_stats['mean_stage1_auroc']:.4f} ± {overall_stats['std_stage1_auroc']:.4f}")
        print(
            f"Stage1 I-AUROC范围: {min(overall_stats['stage1_aurocs']):.4f} - {max(overall_stats['stage1_aurocs']):.4f}")

    if overall_stats['stage1_pixel_aurocs']:
        print(
            f"Stage1 平均P-AUROC: "
            f"{overall_stats['mean_stage1_pixel_auroc']:.4f} ± "
            f"{overall_stats['std_stage1_pixel_auroc']:.4f}"
        )
        print(
            f"Stage1 P-AUROC范围: "
            f"{min(overall_stats['stage1_pixel_aurocs']):.4f} - "
            f"{max(overall_stats['stage1_pixel_aurocs']):.4f}"
        )

    if overall_stats['stage1_aupros']:
        print(
            f"Stage1 平均AUPRO: "
            f"{overall_stats['mean_stage1_aupro']:.4f} ± "
            f"{overall_stats['std_stage1_aupro']:.4f}"
        )
        print(
            f"Stage1 AUPRO范围: "
            f"{min(overall_stats['stage1_aupros']):.4f} - "
            f"{max(overall_stats['stage1_aupros']):.4f}"
        )

    if overall_stats['stage2_accuracies']:
        print(
            f"Stage2 平均准确率: {overall_stats['mean_stage2_accuracy']:.2f}% ± {overall_stats['std_stage2_accuracy']:.2f}%")
        print(
            f"Stage2 准确率范围: {min(overall_stats['stage2_accuracies']):.2f}% - {max(overall_stats['stage2_accuracies']):.2f}%")

    if overall_stats['stage2_macro_f1s']:
        print(
            f"Stage2 平均Macro F1: {overall_stats['mean_stage2_macro_f1']:.2f}% ± {overall_stats['std_stage2_macro_f1']:.2f}%")
        print(
            f"Stage2 Macro F1范围: {min(overall_stats['stage2_macro_f1s']):.2f}% - {max(overall_stats['stage2_macro_f1s']):.2f}%")
    if overall_stats['stage2_precisions']:
        print(
            f"Stage2 平均Precision: {overall_stats['mean_stage2_precision']:.2f}% ± {overall_stats['std_stage2_precision']:.2f}%")
        print(
            f"Stage2 Precision范围: {min(overall_stats['stage2_precisions']):.2f}% - {max(overall_stats['stage2_precisions']):.2f}%")
    if overall_stats['stage2_recalls']:
        print(
            f"Stage2 平均Recall: {overall_stats['mean_stage2_recall']:.2f}% ± {overall_stats['std_stage2_recall']:.2f}%")
        print(
            f"Stage2 Recall范围: {min(overall_stats['stage2_recalls']):.2f}% - {max(overall_stats['stage2_recalls']):.2f}%")

    if overall_stats['failed_categories']:
        print(f"失败类别: {overall_stats['failed_categories']}")

    # 详细的每类别结果
    print(f"\n详细的每类别结果:")
    print(
        f"{'类别':<15} "
        f"{'I-AUROC':<10} "
        f"{'P-AUROC':<10} "
        f"{'AUPRO':<10} "
        f"{'Val-Acc':<12} "
        f"{'Stage2-Acc':<12} "
        f"{'Macro-F1':<12} "
        f"{'缺陷类型数':<10} "
        f"{'状态'}"
    )
    print("-" * 105)

    for category in categories:
        result = individual_results.get(category, {})
        i_auroc = f"{result.get('stage1_auroc', 0):.4f}" if result.get('stage1_auroc') else "N/A"
        p_auroc = f"{result.get('stage1_pixel_auroc', 0):.4f}" if result.get('stage1_pixel_auroc', -1) >= 0 else "N/A"
        aupro = f"{result.get('stage1_aupro', 0):.4f}" if result.get('stage1_aupro', -1) >= 0 else "N/A"

        val_acc = f"{result.get('final_validation_accuracy', 0):.2f}%" if result.get('final_validation_accuracy') else "N/A"
        acc = f"{result.get('stage2_accuracy', 0):.2f}%" if result.get('stage2_accuracy') else "N/A"

        macro_f1 = f"{result.get('stage2_macro_f1', 0):.2f}%" if result.get('stage2_macro_f1') else "N/A"

        defect_count = len(result.get('defect_types', []))
        status = "成功" if result.get('stage1_success') and not result.get('error') else "失败"

        print(
            f"{category:<15} "
            f"{i_auroc:<10} "
            f"{p_auroc:<10} "
            f"{aupro:<10} "
            f"{val_acc:<12} "
            f"{acc:<12} "
            f"{macro_f1:<12} "
            f"{defect_count:<10} "
            f"{status}"
        )

    final_results = {
        'individual_results': individual_results,
        'overall_stats': overall_stats,
        'experiment_type': 'individual_category_training',
        'timestamp': datetime.now().isoformat()
    }

    save_experiment_results(
        final_results,
        "./models/experiment_results.json"
    )

    return final_results

#'''
if __name__ == "__main__":
    import os
    os.environ['CUDA_VISIBLE_DEVICES'] = '1'  
    device = get_safe_device('cuda:0')  

    print("=" * 60)
    print("Training and Testing All 15 MVTec AD Categories Individually")
    print("=" * 60)

    results = run_all_categories_individually()
    print(f"\n Detailed results have been saved to './models/experiment_results.json'")


'''
if __name__ == "__main__":

    #data_dir = "/home/zhangxuanxuan/industry/dataset/MVTecAD"
    data_dir = "/home/zhangxx/datasets/MVTecAD"
    device = get_safe_device('cuda:2')

    result = run_single_category_experiment(
        category='tile',
        data_dir=data_dir,
        device=device,
        base_patch_dir="./patch_features_fixed_check"
    )

    print("\nResult:")
    for key, value in result.items():
        if key != 'data_stats':
            print(f"  {key}: {value}")

'''


