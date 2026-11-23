import torch
from torch.utils.data import Dataset
import os
import numpy as np
from PIL import Image
from collections import defaultdict
import random
import math
import pickle
from torchvision import transforms

MVTEC_CATEGORIES = [
    'bottle', 'cable', 'capsule', 'carpet', 'grid',
    'hazelnut', 'leather', 'metal_nut', 'pill', 'screw',
    'tile', 'toothbrush', 'transistor', 'wood', 'zipper'
]


class MVTecDataset(Dataset):
    def __init__(self, data_dir, categories='all', mode='stage1', split='train', transform=None,
                 stage1_anomaly_results=None, patch_features_dir=None):
        self.data_dir = data_dir
        self.mode = mode
        self.split = split
        self.transform = transform
        self.stage1_anomaly_results = stage1_anomaly_results
        self.patch_features_dir = patch_features_dir
        self.mask_transform = transforms.Compose([
            transforms.Resize((256, 256), interpolation=Image.NEAREST),
            transforms.CenterCrop(224),
            transforms.ToTensor()
        ])

        if categories == 'all':
            self.categories = MVTEC_CATEGORIES
        elif isinstance(categories, str):
            self.categories = [categories]
        elif isinstance(categories, (list, tuple)):
            self.categories = list(categories)
        else:
            raise ValueError(f"categories must be 'all', string, or list/tuple, got {type(categories)}")

        invalid_categories = set(self.categories) - set(MVTEC_CATEGORIES)
        if invalid_categories:
            raise ValueError(f"Invalid categories: {invalid_categories}. Valid categories: {MVTEC_CATEGORIES}")

        self.defect_types = self._get_all_defect_types()
        self.defect_to_idx = {defect: idx for idx, defect in enumerate(self.defect_types)}
        self.num_defect_classes = len(self.defect_types)

        self.feature_augment_factor = 5
        self.noise_std = 0.01
        self.min_samples_per_class = 30

        self.data_list = []

        if self.mode == 'stage2':
            if self.patch_features_dir is None:
                raise ValueError("Stage2 mode requires patch_features_dir parameter")
            if not os.path.exists(self.patch_features_dir):
                raise ValueError(f"Patch features directory not found: {self.patch_features_dir}")

        self._load_data()

        if self.mode == 'stage2' and self.split == 'train':
            self._balance_classes()

        #self._print_data_info()

    def _get_all_defect_types(self):
        all_defect_types = set()

        for category in self.categories:
            category_path = os.path.join(self.data_dir, category)
            if not os.path.exists(category_path):
                print(f"Warning: Category {category} not found at {category_path}")
                continue

            test_path = os.path.join(category_path, 'test')
            if os.path.exists(test_path):
                for item in os.listdir(test_path):
                    item_path = os.path.join(test_path, item)
                    if os.path.isdir(item_path) and item != 'good':
                        all_defect_types.add(item)

        defect_types = sorted(list(all_defect_types))
        return defect_types

    def _load_data(self):
        if self.mode == 'stage1':
            self._load_stage1_data()
        elif self.mode == 'stage2':
            self._load_stage2_patch_features()
        elif self.mode == 'test':
            self._load_test_data()
    def _load_stage1_data(self):
        for category in self.categories:
            category_path = os.path.join(self.data_dir, category)

            if not os.path.exists(category_path):
                print(f"Warning: Category {category} not found, skipping...")
                continue

            split_path = os.path.join(category_path, self.split)

            if not os.path.exists(split_path):
                print(f"Warning: Split path {split_path} not found, skipping...")
                continue

            normal_path = os.path.join(split_path, 'good')

            if os.path.exists(normal_path):
                for img_name in sorted(os.listdir(normal_path)):
                    if img_name.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp')):
                        self.data_list.append({
                            'image_path': os.path.join(normal_path, img_name),
                            'mask_path': None,  # 正常样本没有 mask
                            'category': category,
                            'defect_type': 'good',
                            'is_anomaly': False,
                            'anomaly_label': 0,
                            'defect_idx': -1
                        })

            for defect_name in sorted(os.listdir(split_path)):
                defect_path = os.path.join(split_path, defect_name)

                if defect_name == 'good':
                    continue

                if not os.path.isdir(defect_path):
                    continue

                # defect_idx
                if hasattr(self, 'defect_types') and self.defect_types is not None:
                    if defect_name in self.defect_types:
                        defect_idx = self.defect_types.index(defect_name)
                    else:
                        defect_idx = -1
                else:
                    defect_idx = -1

                for img_name in sorted(os.listdir(defect_path)):
                    if img_name.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp')):

                        image_path = os.path.join(defect_path, img_name)

                        img_stem = os.path.splitext(img_name)[0]
                        mask_name = img_stem + '_mask.png'
                        mask_path = os.path.join(
                            category_path,
                            'ground_truth',
                            defect_name,
                            mask_name
                        )

                        if not os.path.exists(mask_path):
                            print(f"Warning: mask not found: {mask_path}")
                            mask_path = None

                        self.data_list.append({
                            'image_path': image_path,
                            'mask_path': mask_path,
                            'category': category,
                            'defect_type': defect_name,
                            'is_anomaly': True,
                            'anomaly_label': 1,
                            'defect_idx': defect_idx
                        })

    def _load_stage2_patch_features(self):
        if self.split == 'val':
            features_file = os.path.join(self.patch_features_dir, f'val_patch_features.pkl')
        else:
            features_file = os.path.join(self.patch_features_dir, f'{self.split}_patch_features.pkl')

        if not os.path.exists(features_file):
            print(f"未找到{self.split}的patch特征文件 {features_file}")
            return

        for category in self.categories:
            features_file = os.path.join(self.patch_features_dir, f'{self.split}_patch_features.pkl')

            if not os.path.exists(features_file):
                print(f"未找到{category}的patch特征文件 {features_file}")
                continue

            try:
                with open(features_file, 'rb') as f:
                    patch_data = pickle.load(f)
            except Exception as e:
                print(f"加载{category}的patch特征文件失败: {e}")
                continue

            for item in patch_data:
                image_path = item['image_path']
                defect_type = item['defect_type']
                patch_features = item['patch_features']  # [num_patches, feature_dim]
                anomaly_score = item.get('anomaly_score', 0.9)

                if defect_type == 'good':
                    continue

                defect_idx = self.defect_to_idx.get(defect_type, -1)
                if defect_idx == -1:
                    continue

                self.data_list.append({
                    'patch_features': patch_features,  # numpy array [num_patches, feature_dim]
                    'category': category,
                    'defect_type': defect_type,
                    'defect_idx': defect_idx,
                    'image_path': image_path,
                    'anomaly_score': anomaly_score,
                    'is_original': True
                })

    def _load_test_data(self):
        for category in self.categories:
            category_path = os.path.join(self.data_dir, category)
            if not os.path.exists(category_path):
                print(f"Warning: Category {category} not found, skipping...")
                continue

            normal_path = os.path.join(category_path, self.split, 'good')
            if os.path.exists(normal_path):
                for img_name in sorted(os.listdir(normal_path)):
                    if img_name.lower().endswith(('.jpg', '.png', '.jpeg')):
                        self.data_list.append({
                            'image_path': os.path.join(normal_path, img_name),
                            'category': category,
                            'defect_type': 'good',
                            'is_anomaly': False,
                            'anomaly_label': 0,
                            'defect_idx': -1,
                            'defect_class': -1
                        })

            if self.split == 'test':
                test_path = os.path.join(category_path, 'test')
                for defect_name in os.listdir(test_path):
                    defect_path = os.path.join(test_path, defect_name)
                    if os.path.isdir(defect_path) and defect_name != 'good':
                        if defect_name in self.defect_to_idx:
                            for img_name in sorted(os.listdir(defect_path)):
                                if img_name.lower().endswith(('.jpg', '.png', '.jpeg')):
                                    self.data_list.append({
                                        'image_path': os.path.join(defect_path, img_name),
                                        'category': category,
                                        'defect_type': defect_name,
                                        'is_anomaly': True,
                                        'anomaly_label': 1,
                                        'defect_idx': self.defect_to_idx[defect_name],
                                        'defect_class': self.defect_to_idx[defect_name]
                                    })

    def _balance_classes(self):

        if self.mode != 'stage2' or self.split != 'train':
            return

        class_counts = defaultdict(int)
        class_samples = defaultdict(list)

        for i, item in enumerate(self.data_list):
            defect_class = item['defect_idx']
            class_counts[defect_class] += 1
            class_samples[defect_class].append(i)

        if not class_counts:
            return

        max_samples = max(class_counts.values())
        augment_factor = 1.3 if max_samples < 30 else 2.0
        target_samples = min(int(max_samples * augment_factor), max_samples * 3)
        target_samples = max(target_samples, self.min_samples_per_class * 2)

        balanced_data_list = []

        for defect_class, sample_indices in class_samples.items():
            current_count = len(sample_indices)
            for idx in sample_indices:
                balanced_data_list.append(self.data_list[idx])
            if current_count < target_samples * 0.8:
                additional_needed = target_samples - current_count
                augmentation_type = 'mild' if max_samples < 30 else 'train'
                for i in range(additional_needed):
                    source_idx = random.choice(sample_indices)
                    source_item = self.data_list[source_idx].copy()
                    augmented_features = self._augment_patch_features(
                        source_item['patch_features'],
                        augmentation_type=augmentation_type
                    )
                    augmented_item = {
                        'patch_features': augmented_features,
                        'category': source_item['category'],
                        'defect_type': source_item['defect_type'],
                        'defect_idx': source_item['defect_idx'],
                        'image_path': source_item['image_path'],
                        'anomaly_score': source_item['anomaly_score'],
                        'is_original': False,
                        'augmented_from': source_idx,
                        'augmentation_id': i
                    }

                    balanced_data_list.append(augmented_item)
        self.data_list = balanced_data_list

        new_class_counts = defaultdict(int)
        for item in self.data_list:
            new_class_counts[item['defect_idx']] += 1

        print(f"Total training samples: {len(self.data_list)} (Original: {sum(class_counts.values())})")

    def _augment_patch_features(self, patch_features, augmentation_type='train'):
        features = patch_features.copy()
        if augmentation_type == 'mild':
            if random.random() < 0.6:
                noise_std = random.uniform(0.002, 0.01)
                noise = np.random.normal(0, noise_std, features.shape)
                features = features + noise
            if random.random() < 0.5:
                scale_factor = random.uniform(0.95, 1.05)
                features = features * scale_factor
            if random.random() < 0.3 and features.shape[0] > 1:
                keep_ratio = random.uniform(0.8, 0.9)
                keep_num = max(1, int(features.shape[0] * keep_ratio))
                keep_indices = np.random.choice(features.shape[0], keep_num, replace=False)
                features = features[keep_indices]

        elif augmentation_type == 'train':
            aug_methods = []
            if random.random() < 0.8:
                noise_std = random.uniform(0.005, 0.02)
                noise = np.random.normal(0, noise_std, features.shape)
                features = features + noise
                aug_methods.append('noise')
            if random.random() < 0.7:
                scale_factor = random.uniform(0.85, 1.15)
                features = features * scale_factor
                aug_methods.append('scale')
            if features.shape[0] > 1 and random.random() < 0.6:
                keep_ratio = random.uniform(0.5, 0.9)
                keep_num = max(1, int(features.shape[0] * keep_ratio))
                keep_indices = np.random.choice(features.shape[0], keep_num, replace=False)
                features = features[keep_indices]
                aug_methods.append('dropout')
            if features.shape[0] > 1 and random.random() < 0.4:
                alpha = random.uniform(0.1, 0.3)
                indices = np.random.permutation(features.shape[0])
                mixed_features = alpha * features + (1 - alpha) * features[indices]
                features = mixed_features
                aug_methods.append('mixup')
            if random.random() < 0.3:
                mask_ratio = random.uniform(0.1, 0.2)
                mask_size = int(features.shape[1] * mask_ratio)
                mask_start = random.randint(0, features.shape[1] - mask_size)
                features[:, mask_start:mask_start + mask_size] = 0
                aug_methods.append('cutmix')

        return features

    def _print_data_info(self):
        if self.mode == 'stage2':
            defect_counts = defaultdict(int)
            category_counts = defaultdict(int)
            original_counts = defaultdict(int)
            augmented_counts = defaultdict(int)

            for item in self.data_list:
                defect_counts[item['defect_type']] += 1
                category_counts[item['category']] += 1
                if item.get('is_original', True):
                    original_counts[item['defect_type']] += 1
                else:
                    augmented_counts[item['defect_type']] += 1

            for defect, count in defect_counts.items():
                orig_count = original_counts[defect]
                aug_count = augmented_counts[defect]
                defect_idx = self.defect_to_idx.get(defect, -1)
                print(f"    {defect} (idx={defect_idx}): {count} 样本 (原始:{orig_count}, 增强:{aug_count})")
        else:
            normal_count = sum(1 for item in self.data_list if not item['is_anomaly'])
            anomaly_count = sum(1 for item in self.data_list if item['is_anomaly'])

            if anomaly_count > 0:
                defect_counts = defaultdict(int)
                for item in self.data_list:
                    if item['is_anomaly']:
                        defect_counts[item['defect_type']] += 1

                print(f"  缺陷类型分布:")
                for defect, count in defect_counts.items():
                    defect_idx = self.defect_to_idx.get(defect, -1)
                    print(f"    {defect} (idx={defect_idx}): {count}")

    def get_categories(self):

        return self.categories

    def get_defect_types(self):

        return self.defect_types

    def get_class_weights(self):

        if self.mode != 'stage2':
            return None

        class_counts = defaultdict(int)
        for item in self.data_list:
            class_counts[item['defect_idx']] += 1

        if not class_counts:
            return None

        total_samples = sum(class_counts.values())
        num_classes = len(class_counts)

        weights = {}
        for class_idx, count in class_counts.items():
            weights[class_idx] = total_samples / (num_classes * count)

        weight_tensor = torch.ones(self.num_defect_classes)
        for class_idx, weight in weights.items():
            if 0 <= class_idx < self.num_defect_classes:
                weight_tensor[class_idx] = weight

        return weight_tensor

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        item = self.data_list[idx]

        if self.mode == 'stage1' or self.mode == 'test':
            try:
                image = Image.open(item['image_path']).convert('RGB')
            except Exception as e:
                print(f"Error loading image {item['image_path']}: {e}")
                image = Image.new('RGB', (224, 224), color='white')

            if self.transform:
                image = self.transform(image)

            result = {
                'image': image,
                'image_path': item['image_path'],
                'category': item['category'],
                'defect_type': item['defect_type']
            }

            if item['defect_type'] == 'good':
                mask = torch.zeros((1, 224, 224), dtype=torch.float32)
            else:
                mask_path = item.get('mask_path', None)
                if mask_path is not None and os.path.exists(mask_path):
                    mask = Image.open(mask_path).convert('L')
                    mask = self.mask_transform(mask)
                    mask = (mask > 0.5).float()
                else:
                    print(f"Warning: mask not found for {item['image_path']}: {mask_path}")
                    mask = torch.zeros((1, 224, 224), dtype=torch.float32)

            result['mask'] = mask

            if self.mode == 'stage1':
                result.update({
                    'is_anomaly': torch.tensor(item['anomaly_label'], dtype=torch.long),
                    'label': torch.tensor(item['anomaly_label'], dtype=torch.long)
                })
            elif self.mode == 'test':
                result.update({
                    'is_anomaly': torch.tensor(item['anomaly_label'], dtype=torch.long),
                    'anomaly_label': item['anomaly_label'],
                    'defect_idx': torch.tensor(item['defect_idx'] if item['defect_idx'] >= 0 else -1, dtype=torch.long),
                    'defect_class': torch.tensor(item.get('defect_class', -1), dtype=torch.long)
                })

        elif self.mode == 'stage2':

            patch_features = item['patch_features']

            if not isinstance(patch_features, np.ndarray):
                patch_features = np.array(patch_features)

            patch_features_tensor = torch.from_numpy(patch_features).float()

            result = {
                'patch_features': patch_features_tensor,  # [num_patches, feature_dim]
                'label': torch.tensor(item['defect_idx'], dtype=torch.long),
                'defect_idx': torch.tensor(item['defect_idx'], dtype=torch.long),
                'defect_class': torch.tensor(item['defect_idx'], dtype=torch.long),
                'defect_type': item['defect_type'],
                'category': item['category'],
                'image_path': item['image_path'],
                'anomaly_score': item.get('anomaly_score', 0.9),
                'is_original': item.get('is_original', True)
            }

        return result

    def get_sample_info(self, idx):
        if 0 <= idx < len(self.data_list):
            return self.data_list[idx]
        return None



class PatchFeatureExtractor:

    def __init__(self, stage1_model, output_dir):
        self.model = stage1_model
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def extract_and_save_patch_features_by_category(self, dataloader, split_name):

        print(f"开始提取 {split_name} 的patch特征...")

        category_patch_data = defaultdict(list)

        for batch in dataloader:
            images = batch['image'].to(self.model.device)
            image_paths = batch['image_path']
            categories = batch['category']
            defect_types = batch['defect_type']

            anomaly_patches_list = self.model._extract_anomaly_patches(images, return_patch_info=True)

            for i, (patches, patch_info) in enumerate(zip(*anomaly_patches_list)):
                if len(patches) == 0:
                    continue

                patch_features = patches.detach().cpu().numpy()

                category = categories[i] if isinstance(categories, list) else str(categories[i])

                patch_item = {
                    'image_path': image_paths[i] if isinstance(image_paths, list) else str(image_paths[i]),
                    'defect_type': defect_types[i] if isinstance(defect_types, list) else str(defect_types[i]),
                    'patch_features': patch_features,
                    'patch_info': patch_info,
                    'anomaly_score': patch_info.get('selected_scores',
                                                    []).max() if 'selected_scores' in patch_info else 0.9
                }

                category_patch_data[category].append(patch_item)

        total_saved = 0
        for category, patch_data in category_patch_data.items():
            output_file = os.path.join(self.output_dir, f'{category}_{split_name}_patch_features.pkl')
            with open(output_file, 'wb') as f:
                pickle.dump(patch_data, f)

            print(f"已保存 {len(patch_data)} 个{category}类别的patch特征到 {output_file}")
            total_saved += len(patch_data)

        return total_saved


def create_mvtec_dataloaders(data_dir, categories='all', batch_size=32, transform=None,
                             patch_features_dir=None, num_workers=4):
    if isinstance(transform, dict):
        train_transform = transform.get('train', None)
        test_transform = transform.get('test', None)
    else:
        train_transform = transform
        test_transform = transform

    datasets = {}
    datasets['stage1_train'] = MVTecDataset(
        data_dir=data_dir,
        categories=categories,
        mode='stage1',
        split='train',
        transform=transform
    )

    datasets['stage1_test'] = MVTecDataset(
        data_dir=data_dir,
        categories=categories,
        mode='stage1',
        split='test',
        transform=transform
    )

    if patch_features_dir:
        try:
            train_features_file = os.path.join(patch_features_dir, 'train_patch_features.pkl')
            val_features_file = os.path.join(patch_features_dir, 'val_patch_features.pkl')
            test_features_file = os.path.join(patch_features_dir, 'test_patch_features.pkl')

            if os.path.exists(train_features_file):
                train_dataset = MVTecDataset(
                    data_dir=data_dir,
                    categories=categories,
                    mode='stage2',
                    split='train',
                    patch_features_dir=patch_features_dir
                )

                if len(train_dataset) > 0:
                    datasets['stage2_train'] = train_dataset

                else:
                    print(f"Stage2训练数据集为空")

                if os.path.exists(val_features_file):
                    try:
                        val_dataset = MVTecDataset(
                            data_dir=data_dir,
                            categories=categories,
                            mode='stage2',
                            split='val',
                            patch_features_dir=patch_features_dir
                        )
                        if len(val_dataset) > 0:
                            datasets['stage2_val'] = val_dataset
                        else:
                            print(f"Stage2验证数据集为空")
                    except Exception as e:
                        print(f"创建验证数据集失败: {e}")

                if os.path.exists(test_features_file):
                    try:
                        test_dataset = MVTecDataset(
                            data_dir=data_dir,
                            categories=categories,
                            mode='stage2',
                            split='test',
                            patch_features_dir=patch_features_dir
                        )
                        if len(test_dataset) > 0:
                            datasets['stage2_test'] = test_dataset
                        else:
                            print(f"Stage2测试数据集为空")
                    except Exception as e:
                        print(f"创建测试数据集失败: {e}")
            else:
                print(f"未找到patch特征文件: {train_features_file}")

        except Exception as e:
            print(f"创建Stage2数据集失败: {e}")

    dataloaders = {}
    for name, dataset in datasets.items():
        if len(dataset) == 0:
            print(f"跳过创建空数据集 {name} 的DataLoader")
            continue

        if name.startswith('stage2'):
            collate_fn = collate_patch_features
        else:
            collate_fn = None

        try:
            dataloaders[name] = torch.utils.data.DataLoader(
                dataset,
                batch_size=min(batch_size, len(dataset)),
                shuffle=(name.endswith('train')),
                num_workers=num_workers,
                pin_memory=True,
                drop_last=(len(dataset) > batch_size and name.endswith('train')),
                collate_fn=collate_fn
            )
        except Exception as e:
            print(f"创建DataLoader {name} 失败: {e}")
            continue

    return dataloaders, datasets


def collate_patch_features(batch):
    if 'patch_features' not in batch[0]:
        # 标准batch处理
        return torch.utils.data.dataloader.default_collate(batch)

    patch_features_list = []
    labels = []
    other_data = {}

    for item in batch:
        patch_features_list.append(item['patch_features'])  # [num_patches, feature_dim]
        labels.append(item['label'])

        for key, value in item.items():
            if key not in ['patch_features', 'label']:
                if key not in other_data:
                    other_data[key] = []
                other_data[key].append(value)

    max_patches = max(pf.shape[0] for pf in patch_features_list)
    feature_dim = patch_features_list[0].shape[1]

    batch_patch_features = torch.zeros(len(batch), max_patches, feature_dim)

    for i, pf in enumerate(patch_features_list):
        batch_patch_features[i, :pf.shape[0]] = pf

    result = {
        'patch_features': batch_patch_features,
        'label': torch.stack(labels)
    }

    for key, values in other_data.items():
        if isinstance(values[0], torch.Tensor):
            result[key] = torch.stack(values)
        else:
            result[key] = values

    return result


def create_defect_classification_dataset(data_dir, categories='all',
                                         transform=None, split_ratios=(0.6, 0.2, 0.2)):
    import os
    import random
    from PIL import Image
    from torch.utils.data import Dataset
    from torchvision import transforms
    from collections import defaultdict

    if categories == 'all':
        categories = MVTEC_CATEGORIES
    elif isinstance(categories, str):
        categories = [categories]

    if transform is None:
        transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

    all_defect_images = []
    all_defect_types = set()

    print(f"=== 收集异常图像用于分类数据集 ===")
    print(f"类别: {categories}")

    for category in categories:
        category_path = os.path.join(data_dir, category, 'test')
        if not os.path.exists(category_path):
            print(f"警告: {category_path} 不存在")
            continue

        category_count = 0
        for defect_type in os.listdir(category_path):
            defect_path = os.path.join(category_path, defect_type)

            if not os.path.isdir(defect_path) or defect_type == 'good':
                continue

            all_defect_types.add(defect_type)

            for img_name in os.listdir(defect_path):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    all_defect_images.append({
                        'image_path': os.path.join(defect_path, img_name),
                        'category': category,
                        'defect_type': defect_type
                    })
                    category_count += 1

        print(f"  {category}: {category_count} 张异常图像")

    defect_classes = sorted(list(all_defect_types))
    defect_to_idx = {defect: idx for idx, defect in enumerate(defect_classes)}

    print(f"\n总计: {len(all_defect_images)} 张异常图像")
    print(f"缺陷类型数: {len(defect_classes)}")
    print(f"缺陷类型: {defect_classes}")

    for img_info in all_defect_images:
        img_info['label'] = defect_to_idx[img_info['defect_type']]

    images_by_class = defaultdict(list)
    for img_info in all_defect_images:
        images_by_class[img_info['defect_type']].append(img_info)

    train_images = []
    val_images = []
    test_images = []

    train_ratio, val_ratio, test_ratio = split_ratios

    for defect_type, images in images_by_class.items():
        random.shuffle(images)
        n = len(images)

        if n < 3:
            train_images.extend(images)
            print(f"  {defect_type} 样本过少({n}个)，全部用于训练")
            continue

        train_end = max(1, int(n * train_ratio))
        val_end = max(train_end + 1, int(n * (train_ratio + val_ratio)))

        train_images.extend(images[:train_end])
        val_images.extend(images[train_end:val_end])
        test_images.extend(images[val_end:])

    print(f"\n数据集划分:")
    print(f"  训练集: {len(train_images)} 张")
    print(f"  验证集: {len(val_images)} 张")
    print(f"  测试集: {len(test_images)} 张")

    class DefectClassificationDataset(Dataset):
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
                print(f"Error loading {img_info['image_path']}: {e}")
                image = Image.new('RGB', (224, 224), color='white')

            if self.transform:
                image = self.transform(image)

            return {
                'image': image,
                'label': img_info['label'],
                'defect_type': img_info['defect_type'],
                'category': img_info['category'],
                'image_path': img_info['image_path']
            }

    # 创建数据集
    datasets = {
        'train': DefectClassificationDataset(train_images, transform),
        'val': DefectClassificationDataset(val_images, transform),
        'test': DefectClassificationDataset(test_images, transform)
    }

    return datasets, defect_classes


def create_defect_classification_dataloaders(data_dir, categories='all',
                                             batch_size=16, transform=None,
                                             num_workers=4, split_ratios=(0.6, 0.2, 0.2)):
    from torch.utils.data import DataLoader

    datasets, defect_classes = create_defect_classification_dataset(
        data_dir, categories, transform, split_ratios
    )

    dataloaders = {
        'train': DataLoader(
            datasets['train'],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True
        ),
        'val': DataLoader(
            datasets['val'],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        ),
        'test': DataLoader(
            datasets['test'],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
    }

    return dataloaders, defect_classes
