import torch
import torch.nn as nn
import torch.nn.functional as F
from simplenet import SimpleNet, Discriminator, Projection, init_weight
import numpy as np
import os
from sklearn.metrics import f1_score, precision_recall_curve, roc_curve, auc
from collections import defaultdict
from mvtec_hierarchy_builder import MVTecHierarchyBuilder
import copy

class HierarchicalDefectClassifier(nn.Module):

    def __init__(self, in_planes, defect_types, num_classes, hidden=128, category=None):
        super().__init__()
        self.num_classes = num_classes
        self.defect_types = defect_types
        self.category = category

        if category:
            self.hierarchy = MVTecHierarchyBuilder.get_hierarchy(category, defect_types)
        else:
            self.hierarchy = self._build_hierarchy(defect_types)

        #self._print_hierarchy_stats()
        self._validate_hierarchy()
        self.feature_extractor = nn.Sequential(
            nn.Linear(in_planes, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.coarse_classifier = nn.Linear(hidden, len(self.hierarchy))

        self.fine_classifiers = nn.ModuleDict()
        for coarse_name, fine_classes in self.hierarchy.items():
            self.fine_classifiers[coarse_name] = nn.Linear(hidden, len(fine_classes))

    def _print_hierarchy_stats(self):
        total_coarse = len(self.hierarchy)
        total_fine = sum(len(fine) for fine in self.hierarchy.values())
        multi_fine = sum(1 for fine in self.hierarchy.values() if len(fine) > 1)

        print(f"  层次结构统计:")
        print(f"  粗分类数: {total_coarse}")
        print(f"  细分类数: {total_fine}")
        print(f"  有效分组数(>1个细类): {multi_fine}")

        print(f"  详细结构:")
        for coarse_name, fine_classes in self.hierarchy.items():
            if len(fine_classes) > 1:
                print(f"     {coarse_name}: {fine_classes}")
            else:
                print(f"     {coarse_name}: {fine_classes[0]}")

    def _build_hierarchy(self, defect_types):
        return MVTecHierarchyBuilder._auto_group(defect_types)

    def _validate_hierarchy(self):
        covered_classes = set()
        for fine_classes in self.hierarchy.values():
            covered_classes.update(fine_classes)

        missing = set(self.defect_types) - covered_classes
        if missing:
            raise ValueError(
                f"   层次结构验证失败!\n"
                f"   缺少类别: {missing}\n"
                f"   当前hierarchy: {self.hierarchy}\n"
                f"   所需defect_types: {self.defect_types}"
            )

        duplicates = [cls for cls in covered_classes
                      if sum(cls in fine for fine in self.hierarchy.values()) > 1]
        if duplicates:
            raise ValueError(f"类别重复: {duplicates}")

    def forward(self, x):
        if len(x.shape) == 3:
            x = x.mean(dim=1)

        features = self.feature_extractor(x)

        coarse_logits = self.coarse_classifier(features)
        coarse_probs = F.softmax(coarse_logits, dim=1)

        batch_size = x.size(0)
        final_logits = torch.zeros(batch_size, self.num_classes, device=x.device)

        for i, (coarse_name, fine_classes) in enumerate(self.hierarchy.items()):
            fine_logits = self.fine_classifiers[coarse_name](features)
            weight = coarse_probs[:, i:i + 1]

            for j, class_name in enumerate(fine_classes):
                class_idx = self.defect_types.index(class_name)
                final_logits[:, class_idx] += weight.squeeze(1) * fine_logits[:, j]

        return final_logits

class PatchBasedDefectClassifier(torch.nn.Module):

    def __init__(self, in_planes, num_classes, architecture="enhanced_mlp",
                 hidden=512, n_layers=4, dropout=0.5, use_attention=True,
                 use_residual=True, temperature=3.0,
                 use_patch_attention=True, max_patches=16, patch_aggregation="attention"):

        super(PatchBasedDefectClassifier, self).__init__()
        self.num_classes = num_classes
        self.architecture = architecture
        self.temperature = temperature
        self.max_patches = max_patches
        self.patch_aggregation = patch_aggregation
        self.use_patch_attention = use_patch_attention

        # Patch级特征处理
        if use_patch_attention:
            self.patch_attention = PatchAttentionModule(in_planes, hidden // 2)
            effective_input_dim = hidden // 2
        else:
            effective_input_dim = in_planes

        # 构建分类器主体
        if architecture == "enhanced_mlp":
            self.classifier = self._build_enhanced_mlp(effective_input_dim, num_classes,
                                                       hidden, n_layers, dropout,
                                                       use_attention, use_residual)

        else:
            raise ValueError(f"Unknown architecture: {architecture}")

        self.apply(init_weight)

    def _build_enhanced_mlp(self, in_planes, num_classes, hidden, n_layers,
                            dropout, use_attention, use_residual):
        layers = []

        layers.append(nn.Linear(in_planes, hidden))
        layers.append(nn.LayerNorm(hidden))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Dropout(dropout))

        if use_attention:
            layers.append(SelfAttentionBlock(hidden))

        current_dim = hidden
        for i in range(n_layers - 2):
            next_dim = max(hidden // (2 ** (i + 1)), 128)

            if use_residual and (current_dim == next_dim or abs(current_dim - next_dim) < current_dim * 0.5):
                if current_dim != next_dim:
                    layers.append(ResidualBlockWithProjection(current_dim, next_dim, dropout))
                else:
                    layers.append(ResidualBlock(current_dim, dropout))
            else:
                layers.extend([
                    nn.Linear(current_dim, next_dim),
                    nn.LayerNorm(next_dim),
                    nn.ReLU(inplace=True),
                    nn.Dropout(dropout)
                ])
            current_dim = next_dim

        layers.append(nn.Linear(current_dim, num_classes))
        return nn.Sequential(*layers)


    def forward(self, patch_features):
        batch_size = patch_features.shape[0]

        if len(patch_features.shape) == 3:  # [B, P, D]
            if self.use_patch_attention and hasattr(self, 'patch_attention'):
                aggregated_features = self.patch_attention(patch_features)
            else:
                aggregated_features = patch_features.mean(dim=1)
        else:  # [B, D] - 2D输入
            if self.use_patch_attention and hasattr(self, 'patch_attention'):
                patch_features_3d = patch_features.unsqueeze(1)  # [B, D] -> [B, 1, D]
                aggregated_features = self.patch_attention(patch_features_3d)

                # aggregated_features = self.patch_attention.value(patch_features)
            else:
                aggregated_features = patch_features
        logits = self.classifier(aggregated_features)

        return logits / self.temperature

class PatchAttentionModule(nn.Module):

    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

        self.query = nn.Linear(input_dim, output_dim)
        self.key = nn.Linear(input_dim, output_dim)
        self.value = nn.Linear(input_dim, output_dim)

        self.out_proj = nn.Linear(output_dim, output_dim)
        self.norm = nn.LayerNorm(output_dim)

    def forward(self, patch_features):
        if len(patch_features.shape) == 2:  # [B, D]
            output = self.value(patch_features)
            output = self.out_proj(output)
            output = self.norm(output)
            return output

        B, P, D = patch_features.shape
        Q = self.query(patch_features)  # [B, P, D']
        K = self.key(patch_features)  # [B, P, D']
        V = self.value(patch_features)  # [B, P, D']

        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.output_dim ** 0.5)
        attention_weights = F.softmax(attention_scores, dim=-1)  # [B, P, P]

        attended_features = torch.matmul(attention_weights, V)  # [B, P, D']

        aggregated = attended_features.mean(dim=1)  # [B, D']

        output = self.out_proj(aggregated)
        output = self.norm(output)

        return output

class SelfAttentionBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attention = nn.MultiheadAttention(dim, num_heads=8, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        x_expanded = x.unsqueeze(1)
        attn_out, _ = self.attention(x_expanded, x_expanded, x_expanded)
        return self.norm(x + attn_out.squeeze(1))

class ResidualBlock(nn.Module):
    def __init__(self, dim, dropout=0.3):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim)
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(x + self.block(x))

class ResidualBlockWithProjection(nn.Module):

    def __init__(self, in_dim, out_dim, dropout=0.3):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim)
        )
        self.projection = nn.Linear(in_dim, out_dim)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = self.projection(x)
        return self.relu(residual + self.block(x))

class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss

class EnhancedTwoStageSimpleNet(SimpleNet):
    def __init__(self, device,):
        super(EnhancedTwoStageSimpleNet, self).__init__(device)

        class MockLoggerInner:
            def __init__(self):
                self.g_iter = 0

            def add_scalar(self, *args, **kwargs):
                pass

            def add_image(self, *args, **kwargs):
                pass

            def add_histogram(self, *args, **kwargs):
                pass

        class MockLogger:
            def __init__(self):
                self.g_iter = 0
                self.logger = MockLoggerInner()

            def add_scalar(self, *args, **kwargs):
                pass

            def add_image(self, *args, **kwargs):
                pass

            def add_histogram(self, *args, **kwargs):
                pass


        self.logger = MockLogger()

        assert self.logger is not None, "Logger is None after initialization!"
        assert hasattr(self.logger, 'logger'), "Logger missing 'logger' attribute!"
        assert self.logger.logger is not None, "Logger.logger is None!"


        self.stage_mode = "both"
        self.defect_classes = []
        self.defect_classifier = None
        self._stage1_predictions = {}

        self.anomaly_patch_threshold = 0.6
        self.max_patches_per_image = 16
        self.min_patches_per_image = 1

        self.use_feature_augmentation = True
        self.feature_noise_std = 0.01
        self.feature_dropout_prob = 0.1

        self.use_fixed_threshold = False
        self.use_hard_mining = True

        self.ckpt_dir = "./models"
        self.model_dir = "./models"
        self.model_name = "enhanced_two_stage"

        self.training_history = {
            'stage2_train_losses': [],
            'stage2_train_accs': [],
            'stage2_val_losses': [],
            'stage2_val_accs': [],
            'stage2_learning_rates': []}

    def calculate_stage2_metrics(self, test_loader):

        from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
        import numpy as np

        self.defect_classifier.eval()
        old_use_aug = self.use_feature_augmentation
        self.use_feature_augmentation = False

        all_predictions = []
        all_labels = []

        try:
            with torch.no_grad():
                for batch in test_loader:
                    try:
                        if isinstance(batch, dict) and 'patch_features' in batch:
                            patch_features = batch['patch_features'].to(self.device)
                            labels = batch.get('label', batch.get('defect_idx', None))

                            if labels is None:
                                continue

                            if not torch.is_tensor(labels):
                                labels = torch.tensor(labels, device=self.device, dtype=torch.long)
                            else:
                                labels = labels.to(self.device).long()

                            logits = self.defect_classifier(patch_features)
                            predictions = torch.argmax(logits, dim=1)

                            all_predictions.extend(predictions.cpu().numpy().tolist())
                            all_labels.extend(labels.cpu().numpy().tolist())

                        else:
                            images, labels = self._unpack_batch(batch)
                            if images is None:
                                continue

                            defect_labels = self._extract_defect_labels(labels)
                            if defect_labels is None:
                                continue

                            if not torch.is_tensor(defect_labels):
                                defect_labels = torch.tensor(defect_labels, device=self.device, dtype=torch.long)
                            else:
                                defect_labels = defect_labels.to(self.device).long()

                            predictions = self.predict_defect_classes_from_patches(images)
                            predictions = torch.tensor(predictions, device=self.device)

                            all_predictions.extend(predictions.cpu().numpy().tolist())
                            all_labels.extend(defect_labels.cpu().numpy().tolist())

                    except Exception as e:
                        continue
        finally:
            self.use_feature_augmentation = old_use_aug

        if len(all_predictions) == 0 or len(all_labels) == 0:
            return {
                'accuracy': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'f1_score': 0.0,
                'per_class_precision': [0.0] * self.num_defect_classes,
                'per_class_recall': [0.0] * self.num_defect_classes,
                'per_class_f1': [0.0] * self.num_defect_classes,
                'confusion_matrix': np.zeros((self.num_defect_classes, self.num_defect_classes))
            }

        # 计算指标
        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)

        # Accuracy
        accuracy = 100.0 * np.sum(all_predictions == all_labels) / len(all_labels)

        # Precision, Recall, F1 (macro average)
        precision, recall, f1, support = precision_recall_fscore_support(
            all_labels, all_predictions, average='macro', zero_division=0
        )

        # Per-class metrics
        per_class_precision, per_class_recall, per_class_f1, _ = precision_recall_fscore_support(
            all_labels, all_predictions, average=None, zero_division=0
        )

        # Confusion Matrix
        cm = confusion_matrix(all_labels, all_predictions, labels=range(self.num_defect_classes))

        return {
            'accuracy': accuracy,
            'precision': precision * 100,
            'recall': recall * 100,
            'f1_score': f1 * 100,
            'per_class_precision': per_class_precision.tolist(),
            'per_class_recall': per_class_recall.tolist(),
            'per_class_f1': per_class_f1.tolist(),
            'confusion_matrix': cm.tolist(),
            'support': support
        }

    def augment_patch_features(self, patch_features, training=True):
        if not training or not self.use_feature_augmentation:
            return patch_features

        augmented_features = patch_features.clone()
        batch_size, num_patches, feature_dim = augmented_features.shape

        if self.feature_noise_std > 0:
            noise = torch.randn_like(augmented_features) * self.feature_noise_std
            augmented_features = augmented_features + noise

        if self.feature_dropout_prob > 0 and num_patches > 1:
            dropout_mask = torch.rand(batch_size, num_patches, 1, device=patch_features.device)
            dropout_mask = (dropout_mask > self.feature_dropout_prob).float()

            for i in range(batch_size):
                if dropout_mask[i].sum() == 0:
                    keep_idx = torch.randint(0, num_patches, (1,))
                    dropout_mask[i, keep_idx] = 1.0

            augmented_features = augmented_features * dropout_mask

        return augmented_features

    def enhanced_stage1_training(self, training_data, test_data):

        original_meta_epochs = self.meta_epochs
        original_gan_epochs = self.gan_epochs

        print(f"原始参数: {original_meta_epochs} meta epochs, {original_gan_epochs} gan epochs")

        phase1_meta_epochs = original_meta_epochs // 3
        phase1_gan_epochs = original_gan_epochs // 3

        print(f"第一阶段: {phase1_meta_epochs} meta epochs, {phase1_gan_epochs} gan epochs")

        self.meta_epochs = phase1_meta_epochs
        self.gan_epochs = phase1_gan_epochs

        print("执行第一阶段训练...")
        result1 = self.train(training_data, test_data)

        phase2_meta_epochs = original_meta_epochs // 3
        phase2_gan_epochs = original_gan_epochs // 3

        print(f"第二阶段: {phase2_meta_epochs} meta epochs, {phase2_gan_epochs} gan epochs")

        self.meta_epochs = phase2_meta_epochs
        self.gan_epochs = phase2_gan_epochs

        print("执行第二阶段训练...")
        result2 = self.train(training_data, test_data)

        phase3_meta_epochs = original_meta_epochs - phase1_meta_epochs - phase2_meta_epochs
        phase3_gan_epochs = original_gan_epochs - phase1_gan_epochs - phase2_gan_epochs

        print(f"第三阶段: {phase3_meta_epochs} meta epochs, {phase3_gan_epochs} gan epochs")

        self.meta_epochs = phase3_meta_epochs
        self.gan_epochs = phase3_gan_epochs

        print("执行第三阶段训练...")
        result3 = self.train(training_data, test_data)

        self.meta_epochs = original_meta_epochs
        self.gan_epochs = original_gan_epochs

        print("渐进式训练完成")
        return result3

    def _extract_anomaly_patches_enhanced(self, images, return_patch_info=False):

        images = images.to(torch.float).to(self.device)
        batch_size = images.shape[0]

        self.forward_modules.eval()
        if self.pre_proj > 0:
            self.pre_projection.eval()
        self.discriminator.eval()

        with torch.no_grad():
            features, patch_shapes = self._embed(images, provide_patch_shapes=True, evaluation=True)
            if self.pre_proj > 0:
                features = self.pre_projection(features)

            patch_scores = -self.discriminator(features)
            patch_probs = torch.sigmoid(patch_scores)

            patches_per_img = features.shape[0] // batch_size
            patch_probs = patch_probs.view(batch_size, patches_per_img)
            patch_features = features.view(batch_size, patches_per_img, -1)

        anomaly_patches_features = []
        patch_info_list = []

        for i in range(batch_size):
            img_patch_probs = patch_probs[i]
            img_patch_features = patch_features[i]

            if self.use_fixed_threshold:
                mask = img_patch_probs > self.anomaly_patch_threshold
                selected_indices = torch.where(mask)[0]

                if len(selected_indices) < self.min_patches_per_image:
                    _, top_indices = torch.topk(
                        img_patch_probs,
                        min(self.min_patches_per_image, patches_per_img)
                    )
                    selected_indices = top_indices

                if len(selected_indices) > self.max_patches_per_image:
                    selected_scores = img_patch_probs[selected_indices]
                    _, top_k = torch.topk(selected_scores, self.max_patches_per_image)
                    selected_indices = selected_indices[top_k]

                selected_features = img_patch_features[selected_indices]
                anomaly_patches_features.append(selected_features)

                if return_patch_info:
                    patch_info = {
                        'selected_indices': selected_indices.cpu().numpy(),
                        'selected_scores': img_patch_probs[selected_indices].cpu().numpy(),
                        'adaptive_threshold': self.anomaly_patch_threshold,
                        'total_patches': patches_per_img,
                        'anomaly_patch_count': len(selected_indices)
                    }
                    patch_info_list.append(patch_info)

                continue

            prob_mean = img_patch_probs.mean().item()
            prob_std = img_patch_probs.std().item()
            prob_max = img_patch_probs.max().item()

            if prob_max > 0.8:
                adaptive_threshold = max(
                    self.anomaly_patch_threshold,
                    min(0.7, prob_mean + 0.7 * prob_std)
                )
            else:
                adaptive_threshold = max(
                    self.anomaly_patch_threshold * 0.8,
                    prob_mean + 0.3 * prob_std
                )

            high_conf_mask = img_patch_probs > max(adaptive_threshold, 0.7)
            high_conf_indices = torch.where(high_conf_mask)[0]

            medium_conf_mask = (img_patch_probs > adaptive_threshold) & (img_patch_probs <= 0.7)
            medium_conf_indices = torch.where(medium_conf_mask)[0]

            selected_indices = []

            if len(high_conf_indices) > 0:
                selected_indices.extend(high_conf_indices.tolist())

            if len(selected_indices) < self.min_patches_per_image and len(medium_conf_indices) > 0:
                needed = self.min_patches_per_image - len(selected_indices)
                medium_scores = img_patch_probs[medium_conf_indices]
                _, top_medium = torch.topk(medium_scores, min(needed, len(medium_conf_indices)))
                selected_indices.extend(medium_conf_indices[top_medium].tolist())

            if len(selected_indices) < self.min_patches_per_image:
                needed = self.min_patches_per_image - len(selected_indices)
                _, top_global = torch.topk(img_patch_probs, min(needed + len(selected_indices), patches_per_img))
                top_global = [idx.item() for idx in top_global if idx.item() not in selected_indices]
                selected_indices.extend(top_global[:needed])

            selected_indices = torch.tensor(selected_indices, device=img_patch_probs.device)

            if len(selected_indices) > self.max_patches_per_image:
                selected_scores = img_patch_probs[selected_indices]
                sorted_indices = selected_indices[torch.argsort(selected_scores, descending=True)]

                step = max(1, len(sorted_indices) // self.max_patches_per_image)
                selected_indices = sorted_indices[::step][:self.max_patches_per_image]

            selected_features = img_patch_features[selected_indices]
            anomaly_patches_features.append(selected_features)

            if return_patch_info:
                patch_info = {
                    'selected_indices': selected_indices.cpu().numpy(),
                    'selected_scores': img_patch_probs[selected_indices].cpu().numpy(),
                    'adaptive_threshold': adaptive_threshold,
                    'total_patches': patches_per_img,
                    'anomaly_patch_count': len(selected_indices),
                    'high_conf_count': len(high_conf_indices),
                    'medium_conf_count': len(medium_conf_indices)
                }
                patch_info_list.append(patch_info)

        if return_patch_info:
            return anomaly_patches_features, patch_info_list
        return anomaly_patches_features


    def save_stage2_checkpoint(self, save_dir=None, filename_prefix=None, extra_info=None):
        if not hasattr(self, 'defect_classifier') or self.defect_classifier is None:
            return None

        if save_dir is None:
            save_dir = self.model_dir if hasattr(self, 'model_dir') else "./models"

        os.makedirs(save_dir, exist_ok=True)

        if filename_prefix is None:
            category = getattr(self, 'category', 'unknown')
            filename_prefix = f"{category}_stage2"

        stage2_ckpt_path = os.path.join(save_dir, f"{filename_prefix}_checkpoint.pth")

        checkpoint = {
            'defect_classifier': self.defect_classifier.state_dict(),
            'defect_classes': getattr(self, 'defect_classes', []),
            'num_defect_classes': getattr(self, 'num_defect_classes', 0),
            'category': getattr(self, 'category', None),
            'target_embed_dimension': getattr(self, 'target_embed_dimension', None),
            'anomaly_patch_threshold': getattr(self, 'anomaly_patch_threshold', None),
            'max_patches_per_image': getattr(self, 'max_patches_per_image', None),
            'stage_mode': getattr(self, 'stage_mode', 'both'),
        }

        if extra_info and isinstance(extra_info, dict):
            checkpoint.update(extra_info)

        torch.save(checkpoint, stage2_ckpt_path)
        print(f"Stage 2 checkpoint saved: {stage2_ckpt_path}")
        return stage2_ckpt_path

    def load(self, backbone, layers_to_extract_from, device, input_shape,
             pretrain_embed_dimension, target_embed_dimension, patchsize=3,
             patchstride=1, embedding_size=None, meta_epochs=1, aed_meta_epochs=1,
             gan_epochs=1, noise_std=0.05, mix_noise=1, noise_type="GAU",
             dsc_layers=2, dsc_hidden=None, dsc_margin=.8, dsc_lr=0.0002,
             train_backbone=False, auto_noise=0, cos_lr=False, lr=1e-3,
             pre_proj=0, proj_layer_type=0, defect_classes=None,
             category=None,
             stage2_architecture="enhanced_mlp",stage2_hidden=128,stage2_layers=3,
             stage2_lr=0.005,stage2_epochs=40,stage2_use_attention=True,stage2_use_residual=True,
             stage2_use_focal_loss=False,stage2_use_label_smoothing=True,stage2_focal_alpha=1.0,
             stage2_focal_gamma=1.5,stage2_label_smoothing=0.15,
             stage2_temperature=1.2,stage2_scheduler_type="cosine",
             stage2_weight_decay=5e-4,stage2_gradient_clip=1.0,
             anomaly_patch_threshold=0.6,max_patches_per_image=16,
             use_feature_augmentation=True,
             feature_noise_std=0.01,
             feature_dropout_prob=0.1,
             use_hierarchical=False,

             use_fixed_threshold=False,
             use_hard_mining=True,
             **kwargs):

        super().load(backbone, layers_to_extract_from, device, input_shape,
                     pretrain_embed_dimension, target_embed_dimension, patchsize,
                     patchstride, embedding_size, meta_epochs, aed_meta_epochs,
                     gan_epochs, noise_std, mix_noise, noise_type, dsc_layers,
                     dsc_hidden, dsc_margin, dsc_lr, train_backbone, auto_noise,
                     cos_lr, lr, pre_proj, proj_layer_type, **kwargs)

        self.category = category

        if defect_classes is None:
            print("未提供defect_classes，使用默认类别")
            self.defect_classes = ['crack', 'pit', 'scratch']
        else:
            self.defect_classes = defect_classes
        self.num_defect_classes = len(self.defect_classes)

        self.use_feature_augmentation = use_feature_augmentation
        self.feature_noise_std = feature_noise_std
        self.feature_dropout_prob = feature_dropout_prob

        self.anomaly_patch_threshold = anomaly_patch_threshold
        self.max_patches_per_image = max_patches_per_image

        self._extract_anomaly_patches = self._extract_anomaly_patches_enhanced
        self.use_hierarchical = use_hierarchical

        self.use_fixed_threshold = use_fixed_threshold
        self.use_hard_mining = use_hard_mining


        if use_hierarchical:
            self.defect_classifier = HierarchicalDefectClassifier(
                in_planes=self.target_embed_dimension,
                defect_types=self.defect_classes,
                num_classes=self.num_defect_classes,
                hidden=stage2_hidden,
                category=category
            )
            print(f"Initialized HierarchicalDefectClassifier with {self.num_defect_classes} classes")
            print(f"Hierarchy: {self.defect_classifier.hierarchy}")
        else :
            self.defect_classifier = PatchBasedDefectClassifier(
            in_planes=self.target_embed_dimension,num_classes=self.num_defect_classes,
            architecture=stage2_architecture,hidden=stage2_hidden,n_layers=stage2_layers,
            dropout=0.3,use_attention=stage2_use_attention,use_residual=stage2_use_residual,
            temperature=stage2_temperature,use_patch_attention=True,
            max_patches=max_patches_per_image,patch_aggregation="attention"
        )
            print(f"Initialized HierarchicalDefectClassifier with {self.num_defect_classes} classes")
        self.defect_classifier.to(self.device)

        self.stage2_lr = stage2_lr
        self.stage2_epochs = stage2_epochs
        self.stage2_weight_decay = stage2_weight_decay
        self.stage2_gradient_clip = stage2_gradient_clip

        stage2_params = list(self.defect_classifier.parameters())


        self.stage2_opt = torch.optim.AdamW(
            stage2_params,
            lr=self.stage2_lr,
            weight_decay=self.stage2_weight_decay
        )

        if stage2_scheduler_type == "cosine":
            self.stage2_schl = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.stage2_opt, T_max=self.stage2_epochs, eta_min=self.stage2_lr * 0.01
            )
        elif stage2_scheduler_type == "step":
            self.stage2_schl = torch.optim.lr_scheduler.StepLR(
                self.stage2_opt, step_size=self.stage2_epochs // 3, gamma=0.3
            )
        elif stage2_scheduler_type == "reduce_on_plateau":
            self.stage2_schl = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.stage2_opt, mode='min', patience=5, factor=0.5
            )
        else:
            self.stage2_schl = None

        self.stage2_use_focal_loss = stage2_use_focal_loss
        self.stage2_use_label_smoothing = stage2_use_label_smoothing
        self.stage2_label_smoothing = stage2_label_smoothing
        self.stage2_focal_alpha = stage2_focal_alpha
        self.stage2_focal_gamma = stage2_focal_gamma

        if stage2_use_focal_loss:
                self.stage2_criterion = FocalLoss(
                    alpha=stage2_focal_alpha,
                    gamma=stage2_focal_gamma
                )
        else:
            #self.stage2_criterion = nn.CrossEntropyLoss()
            smoothing = stage2_label_smoothing if stage2_use_label_smoothing else 0.0
            self.stage2_criterion = nn.CrossEntropyLoss(label_smoothing=smoothing)
            print(f"Stage2 使用 CrossEntropyLoss with label_smoothing={smoothing}")

    def _extract_defect_labels(self, labels):

        if labels is None:
            return None

        defect_labels = None
        if isinstance(labels, dict):
            defect_labels = labels.get('defect_idx',
                                       labels.get('label',
                                                  labels.get('defect_class', None)))

            if defect_labels is None and 'defect_type' in labels:
                dtypes = labels['defect_type']
                if torch.is_tensor(dtypes):
                    dtypes = dtypes.tolist()
                if isinstance(dtypes, np.ndarray):
                    dtypes = dtypes.tolist()
                if not isinstance(dtypes, (list, tuple)):
                    dtypes = [dtypes]

                name2idx = {name: i for i, name in enumerate(self.defect_classes)}

                defect_labels = []
                for dtype in dtypes:
                    if isinstance(dtype, str):
                        dtype_lower = dtype.lower()
                        if dtype_lower == 'good':
                            continue
                        elif dtype_lower in name2idx:
                            defect_labels.append(name2idx[dtype_lower])
                        else:
                            print(f"发现未知缺陷类型 '{dtype}'，将其添加到类别列表")
                            if dtype_lower not in [cls.lower() for cls in self.defect_classes]:
                                self.defect_classes.append(dtype_lower)
                                self.num_defect_classes = len(self.defect_classes)
                                name2idx[dtype_lower] = len(self.defect_classes) - 1
                            defect_labels.append(name2idx[dtype_lower])
                    else:
                        defect_labels.append(int(dtype) if dtype != 'good' else -1)

                defect_labels = [label for label in defect_labels if label >= 0]

        elif isinstance(labels, (tuple, list)) and len(labels) > 0:
            defect_labels = labels[0] if len(labels) > 1 else labels

        if torch.is_tensor(defect_labels):
            defect_labels = defect_labels.cpu().numpy().tolist()
        elif isinstance(defect_labels, np.ndarray):
            defect_labels = defect_labels.tolist()
        elif not isinstance(defect_labels, (list, tuple)):
            defect_labels = [defect_labels] if defect_labels is not None else None

        if defect_labels is not None:
            if isinstance(defect_labels, list):
                invalid = [l for l in defect_labels if not (0 <= l < self.num_defect_classes)]
                if invalid:
                    raise ValueError(
                        f"标签值超出范围 [0, {self.num_defect_classes}): {invalid}\n"
                        f"当前定义的缺陷类别: {self.defect_classes}"
                    )

        return defect_labels

    def _unpack_batch(self, batch):

        if isinstance(batch, dict):
            imgs = batch.get("image", batch.get("img", None))
            if imgs is None:
                if 'patch_features' in batch:
                    return None, batch
                else:
                    raise KeyError("Batch missing both 'image' and 'patch_features' keys.")
            return imgs.to(torch.float).to(self.device), {k: v for k, v in batch.items() if k not in ("image", "img")}
        elif isinstance(batch, (list, tuple)):
            imgs = batch[0].to(torch.float).to(self.device)
            lbls = batch[1] if len(batch) > 1 else None
            return imgs.to(self.device), lbls
        else:
            raise TypeError(f"Unknown batch type: {type(batch)}")

    def predict_defect_classes_from_patches(self, images, return_confidence=False,
                                            return_patch_info=False, return_class_probs=False):
        self.defect_classifier.eval()
        old_use_aug = self.use_feature_augmentation
        self.use_feature_augmentation = False

        try:
            with torch.no_grad():
                if return_patch_info:
                    anomaly_patches, patch_info = self._extract_anomaly_patches(images, return_patch_info=True)
                else:
                    anomaly_patches = self._extract_anomaly_patches(images)

                if len(anomaly_patches) == 0:
                    batch_size = images.shape[0] if hasattr(images, 'shape') else len(images)
                    default_preds = [0] * batch_size
                    if return_confidence:
                        default_confs = [0.0] * batch_size
                    if return_class_probs:
                        default_probs = [torch.zeros(self.num_defect_classes)] * batch_size

                    result = [default_preds]
                    if return_confidence:
                        result.append(default_confs)
                    if return_class_probs:
                        result.append(default_probs)
                    if return_patch_info:
                        result.append([{}] * batch_size)

                    return result[0] if len(result) == 1 else tuple(result)

                batch_size = len(anomaly_patches)
                max_patches = max(len(patches) for patches in anomaly_patches if len(patches) > 0)


                batch_patch_features = torch.zeros(batch_size, max_patches,
                                                   anomaly_patches[0].shape[-1], device=self.device)

                for i, patches in enumerate(anomaly_patches):
                    if len(patches) > 0:
                        batch_patch_features[i, :len(patches)] = patches

                logits = self.defect_classifier(batch_patch_features)
                probs = F.softmax(logits, dim=1)
                preds = torch.argmax(logits, dim=1).cpu().numpy().tolist()
                confidences = torch.max(probs, dim=1)[0].cpu().numpy().tolist()


                if max_patches == 0:
                    default_preds = [0] * batch_size
                    result = [default_preds]
                    if return_confidence:
                        result.append([0.0] * batch_size)
                    if return_class_probs:
                        result.append([torch.zeros(self.num_defect_classes)] * batch_size)
                    if return_patch_info:
                        result.append([{}] * batch_size)
                    return result[0] if len(result) == 1 else tuple(result)

                batch_patch_features = torch.zeros(batch_size, max_patches,
                                                   anomaly_patches[0].shape[-1], device=self.device)

                for i, patches in enumerate(anomaly_patches):
                    if len(patches) > 0:
                        batch_patch_features[i, :len(patches)] = patches

                logits = self.defect_classifier(batch_patch_features)
                probs = F.softmax(logits, dim=1)
                preds = torch.argmax(logits, dim=1).cpu().numpy().tolist()
                confidences = torch.max(probs, dim=1)[0].cpu().numpy().tolist()
        finally:
            self.use_feature_augmentation = old_use_aug

        result = [preds]
        if return_confidence:
            result.append(confidences)
        if return_class_probs:
            result.append([probs[i] for i in range(len(probs))])
        if return_patch_info:
            result.append(patch_info if return_patch_info else [{}] * batch_size)

        return result[0] if len(result) == 1 else tuple(result)

    def train_stage1(self, training_data, test_data, optimize_threshold=True):
        result = self.train(training_data, test_data)
        return result

    def _validate_stage2_patches(self, test_data):
        self.defect_classifier.eval()
        old_use_aug = self.use_feature_augmentation
        self.use_feature_augmentation = False

        correct = 0
        total = 0

        try:
            with torch.no_grad():
                for batch in test_data:
                    try:
                        defect_labels = None

                        if isinstance(batch, dict) and 'patch_features' in batch:
                            patch_features = batch['patch_features'].to(self.device)
                            defect_labels = batch.get('defect_labels',
                                                      batch.get('label',
                                                                batch.get('defect_class',
                                                                          batch.get('defect_idx', None))))

                            if defect_labels is not None:
                                if not torch.is_tensor(defect_labels):
                                    defect_labels = torch.tensor(defect_labels, device=self.device, dtype=torch.long)
                                else:
                                    defect_labels = defect_labels.to(self.device).long()

                            logits = self.defect_classifier(patch_features)
                            predictions = torch.argmax(logits, dim=1)

                            if defect_labels is not None:
                                total += defect_labels.size(0)
                                correct += predictions.eq(defect_labels).sum().item()
                            continue

                        else:
                            images, labels = self._unpack_batch(batch)
                            if images is None:
                                continue

                            defect_labels = self._extract_defect_labels(labels)

                        if defect_labels is None:
                            continue

                        if not torch.is_tensor(defect_labels):
                            defect_labels = torch.tensor(defect_labels, device=self.device, dtype=torch.long)
                        else:
                            defect_labels = defect_labels.to(self.device).long()

                        predictions = self.predict_defect_classes_from_patches(images)
                        predictions = torch.tensor(predictions, device=self.device)

                        total += defect_labels.size(0)
                        correct += predictions.eq(defect_labels).sum().item()

                    except Exception as e:
                        print(f"验证时出错: {e}")
                        continue
        finally:
            self.use_feature_augmentation = old_use_aug

        return 100. * correct / total if total > 0 else 0.0

    def set_stage_mode(self, mode):
        assert mode in ["stage1", "stage2", "both"]
        self.stage_mode = mode
        print(f"设置模式为: {mode}")

    def calculate_enhanced_anomaly_scores(self, images):
        images = images.to(torch.float).to(self.device)
        batch_size = images.shape[0]

        self.forward_modules.eval()
        if self.pre_proj > 0:
            self.pre_projection.eval()
        self.discriminator.eval()

        with torch.no_grad():
            features, patch_shapes = self._embed(images, provide_patch_shapes=True, evaluation=True)
            if self.pre_proj > 0:
                features = self.pre_projection(features)

            patch_logits = -self.discriminator(features)

            patch_probs = torch.sigmoid(patch_logits)

            features_per_image = features.shape[0] // batch_size
            patch_probs_reshaped = patch_probs.view(batch_size, features_per_image)

            image_scores = []
            for i in range(batch_size):
                img_probs = patch_probs_reshaped[i]

                max_prob = torch.max(img_probs).item()

                k = max(1, int(features_per_image * 0.25))
                topk_probs, _ = torch.topk(img_probs, k)
                high_mean = torch.mean(topk_probs).item()

                spatial_weighted = torch.mean(img_probs).item()

                weighted_score = 0.6 * max_prob + 0.3 * high_mean + 0.1 * spatial_weighted

                image_scores.append(weighted_score)

            return image_scores



    def predict_anomaly_scores(self, images):

        return self.calculate_enhanced_anomaly_scores(images)

    def train_stage2_simple(self, train_loader, val_loader=None, test_loader=None, use_hierarchical=F):

        if not hasattr(self, 'defect_classifier') or self.defect_classifier is None:
            print("Stage2分类器未初始化")
            return 0.0

        print(f"  分类器类型: {type(self.defect_classifier).__name__}")  # 添加这行
        print(f"  use_hierarchical参数: {use_hierarchical}")

        if not hasattr(self, 'training_history'):
            self.training_history = {}

        if not self.training_history.get('stage2_train_losses'):
            self.training_history.update({
                'stage2_train_losses': [],
                'stage2_train_accs': [],
                'stage2_val_losses': [],
                'stage2_val_accs': [],
                'stage2_learning_rates': []
            })
            print("初始化训练历史记录")

        if use_hierarchical:
            if not self.training_history.get('stage2_coarse_accs'):
                self.training_history['stage2_coarse_accs'] = []
                self.training_history['stage2_fine_accs'] = []
                print("初始化层次化分类监控指标")

        optimizer = torch.optim.AdamW(
            self.defect_classifier.parameters(),
            lr=getattr(self, 'stage2_lr', 0.001),
            weight_decay=getattr(self, 'stage2_weight_decay', 1e-4)
        )

        scheduler_type = getattr(self, 'stage2_scheduler_type', 'step')
        if scheduler_type == 'step':
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
        elif scheduler_type == 'cosine':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
        else:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

        if getattr(self, 'stage2_use_focal_loss', False):
            criterion = FocalLoss(
                alpha=getattr(self, 'stage2_focal_alpha', 1.0),
                gamma=getattr(self, 'stage2_focal_gamma', 2.0)
            )
        else:
            #criterion = nn.CrossEntropyLoss(label_smoothing=getattr(self, 'stage2_label_smoothing', 0.0))
            use_label_smoothing = getattr(self, 'stage2_use_label_smoothing', False)
            label_smoothing_value = getattr(self, 'stage2_label_smoothing', 0.0)
            smoothing = label_smoothing_value if use_label_smoothing else 0.0
            criterion = nn.CrossEntropyLoss(label_smoothing=smoothing)

        patience = 15
        best_val_acc = 0.0
        patience_counter = 0
        best_model_state = None

        epochs = getattr(self, 'stage2_epochs', 40)

        for epoch in range(epochs):
            self.defect_classifier.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0

            train_coarse_correct = 0 if use_hierarchical else None
            train_coarse_total = 0 if use_hierarchical else None

            #for batch in train_loader:
            for batch_idx, batch in enumerate(train_loader):
                try:
                    if isinstance(batch, dict):
                        if 'patch_features' in batch:
                            patch_features = batch['patch_features'].to(self.device)
                            labels = batch.get('label', batch.get('defect_idx', None))
                        else:
                            images = batch['image'].to(self.device)
                            patch_features_list = self._extract_anomaly_patches(images)
                            max_patches = max(len(patches) for patches in patch_features_list)
                            batch_size = len(patch_features_list)
                            patch_features = torch.zeros(
                                batch_size, max_patches, patch_features_list[0].shape[-1],
                                device=self.device
                            )
                            for i, patches in enumerate(patch_features_list):
                                patch_features[i, :len(patches)] = patches
                            labels = self._extract_defect_labels(batch)

                        if labels is None:
                            continue

                        if not torch.is_tensor(labels):
                            labels = torch.tensor(labels, device=self.device, dtype=torch.long)
                        else:
                            labels = labels.to(self.device).long()

                    patch_features = self.augment_patch_features(patch_features, training=True)

                    optimizer.zero_grad()
                    outputs = self.defect_classifier(patch_features)

                    if len(outputs.shape) == 2 and len(labels.shape) == 1:
                        # [B, num_classes] ,[B]
                        loss = criterion(outputs, labels)
                        _, predicted = outputs.max(1)
                        train_total += labels.size(0)
                        train_correct += predicted.eq(labels).sum().item()
                    else:
                        print(f"不常见的outputs形状: {outputs.shape}, labels形状: {labels.shape}")
                        if len(outputs.shape) == 3:
                            outputs = outputs.mean(dim=1)  # outputs[:, 0, :]
                        if len(labels.shape) == 0:
                            labels = labels.unsqueeze(0)

                        loss = criterion(outputs, labels)
                        _, predicted = outputs.max(1)
                        train_total += labels.size(0)
                        train_correct += predicted.eq(labels).sum().item()

                    loss.backward()

                    if hasattr(self, 'stage2_gradient_clip') and self.stage2_gradient_clip > 0:
                        torch.nn.utils.clip_grad_norm_(self.defect_classifier.parameters(),
                                                       self.stage2_gradient_clip)

                    optimizer.step()
                    train_loss += loss.item()

                except Exception as e:
                    print(f"训练批次错误: {e}")
                    continue
            train_acc = 100.0 * train_correct / train_total if train_total > 0 else 0
            avg_train_loss = train_loss / len(train_loader)

            self.training_history['stage2_train_losses'].append(avg_train_loss)
            self.training_history['stage2_train_accs'].append(train_acc)
            self.training_history['stage2_learning_rates'].append(optimizer.param_groups[0]['lr'])

            val_acc = 0.0
            val_loss = 0.0
            if val_loader:
                val_acc, val_loss = self._validate_stage2_with_loss(val_loader, criterion)
                self.training_history['stage2_val_accs'].append(val_acc)
                self.training_history['stage2_val_losses'].append(val_loss)

                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    patience_counter = 0
                    best_model_state = {
                        'defect_classifier': self.defect_classifier.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'epoch': epoch,
                        'val_acc': val_acc
                    }
                else:
                    patience_counter += 1
            else:
                if train_acc > best_val_acc:
                    best_val_acc = train_acc
                    best_model_state = {
                        'defect_classifier': self.defect_classifier.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'epoch': epoch,
                        'train_acc': train_acc
                    }

            if scheduler_type == 'plateau' and val_loader:
                scheduler.step(val_loss)
            else:
                scheduler.step()

            if (epoch + 1) % 10 == 0 or epoch == 0:
                classifier_type = "Hierarchical" if use_hierarchical else "Standard"
                if val_loader:
                    print(f'[{classifier_type}] Epoch [{epoch + 1}/{epochs}] '
                          f'Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}%, '
                          f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%, '
                          f'Best Val: {best_val_acc:.2f}%')
                else:
                    print(f'[{classifier_type}] Epoch [{epoch + 1}/{epochs}] '
                          f'Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}%')

            if val_loader and patience_counter >= patience:
                print(f'Early stopping at epoch {epoch + 1}')
                print(f'Best validation accuracy: {best_val_acc:.2f}%')
                break

        if best_model_state:
            self.defect_classifier.load_state_dict(best_model_state['defect_classifier'])

        print(f"\n训练历史统计:")
        print(f"  记录的训练轮数: {len(self.training_history['stage2_train_losses'])}")
        print(f"  记录的验证轮数: {len(self.training_history['stage2_val_losses'])}")
        if use_hierarchical:
            print(f"  分类器类型: HierarchicalDefectClassifier")

        return best_val_acc

    def train_stage2_with_hard_mining(self, train_loader, val_loader=None, test_loader=None):

        if not hasattr(self, 'defect_classifier') or self.defect_classifier is None:
            print("Stage2分类器未初始化")
            return 0.0

        if not hasattr(self, 'training_history'):
            self.training_history = {}

        if not self.training_history.get('stage2_train_losses'):
            self.training_history.update({
                'stage2_train_losses': [],
                'stage2_train_accs': [],
                'stage2_val_losses': [],
                'stage2_val_accs': [],
                'stage2_learning_rates': []
            })


        optimizer = torch.optim.AdamW(
            self.defect_classifier.parameters(),
            lr=getattr(self, 'stage2_lr', 0.0001),
            weight_decay=getattr(self, 'stage2_weight_decay', 1e-3)
        )

        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)

        use_focal_loss = getattr(self, 'stage2_use_focal_loss', False)
        use_label_smoothing = getattr(self, 'stage2_use_label_smoothing', False)
        label_smoothing_value = getattr(self, 'stage2_label_smoothing', 0.0)

        if use_focal_loss:
            focal_alpha = getattr(self, 'stage2_focal_alpha', 1.0)
            focal_gamma = getattr(self, 'stage2_focal_gamma', 2.0)

            def criterion_for_mining(outputs, targets):
                ce_loss = F.cross_entropy(outputs, targets, reduction='none')
                pt = torch.exp(-ce_loss)
                focal_loss = focal_alpha * (1 - pt) ** focal_gamma * ce_loss
                return focal_loss

            criterion_for_val = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)

        else:
            smoothing = label_smoothing_value if use_label_smoothing else 0.0
            criterion_for_mining = nn.CrossEntropyLoss(label_smoothing=smoothing, reduction='none')
            criterion_for_val = nn.CrossEntropyLoss(label_smoothing=smoothing)

        patience = 15
        best_val_acc = 0.0
        patience_counter = 0
        best_model_state = None
        epochs = getattr(self, 'stage2_epochs', 60)

        hard_sample_ratio = 0.6
        confidence_threshold = 0.65
        loss_warmup_epochs = 8
        initial_hard_weight = 2.0
        final_hard_weight = 1.5

        for epoch in range(epochs):
            self.defect_classifier.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            hard_samples_count = 0

            for batch_idx, batch in enumerate(train_loader):
                try:
                    if isinstance(batch, dict):
                        if 'patch_features' in batch:
                            patch_features = batch['patch_features'].to(self.device)
                            labels = batch.get('label', batch.get('defect_idx', None))
                        else:
                            continue

                        if labels is None:
                            continue

                        if not torch.is_tensor(labels):
                            labels = torch.tensor(labels, device=self.device, dtype=torch.long)
                        else:
                            labels = labels.to(self.device).long()

                    # 特征空间数据增强
                    patch_features = self.augment_patch_features(patch_features, training=True)

                    # 前向传播
                    optimizer.zero_grad()
                    outputs = self.defect_classifier(patch_features)

                    # 困难样本挖掘策略
                    if epoch >= loss_warmup_epochs:
                        loss_per_sample = criterion_for_mining(outputs, labels)

                        num_hard = max(1, int(len(loss_per_sample) * hard_sample_ratio))
                        hard_indices = torch.topk(loss_per_sample, num_hard)[1]

                        probs = F.softmax(outputs, dim=1)
                        max_probs = probs.max(dim=1)[0]
                        uncertain_mask = max_probs < confidence_threshold

                        hard_mask = torch.zeros_like(loss_per_sample, dtype=torch.bool)
                        hard_mask[hard_indices] = True
                        hard_mask = hard_mask | uncertain_mask

                        progress = (epoch - loss_warmup_epochs) / (epochs - loss_warmup_epochs)
                        current_hard_weight = initial_hard_weight - (initial_hard_weight - final_hard_weight) * progress

                        weights = torch.ones_like(loss_per_sample)
                        weights[hard_mask] = current_hard_weight

                        loss = (loss_per_sample * weights).mean()
                        hard_samples_count += hard_mask.sum().item()
                    else:
                        if use_focal_loss:
                            loss = criterion_for_val(outputs, labels)
                        else:
                            loss = criterion_for_mining(outputs, labels).mean()

                    loss.backward()

                    if hasattr(self, 'stage2_gradient_clip') and self.stage2_gradient_clip > 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.defect_classifier.parameters(),
                            self.stage2_gradient_clip
                        )

                    optimizer.step()
                    train_loss += loss.item()

                    _, predicted = outputs.max(1)
                    train_total += labels.size(0)
                    train_correct += predicted.eq(labels).sum().item()

                except Exception as e:
                    print(f"训练批次错误: {e}")
                    continue
            train_acc = 100.0 * train_correct / train_total if train_total > 0 else 0
            avg_train_loss = train_loss / len(train_loader)

            self.training_history['stage2_train_losses'].append(avg_train_loss)
            self.training_history['stage2_train_accs'].append(train_acc)
            self.training_history['stage2_learning_rates'].append(optimizer.param_groups[0]['lr'])

            val_acc = 0.0
            val_loss = 0.0
            if val_loader:
                val_acc, val_loss = self._validate_stage2_with_loss(val_loader, criterion_for_val)
                self.training_history['stage2_val_accs'].append(val_acc)
                self.training_history['stage2_val_losses'].append(val_loss)

                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    patience_counter = 0
                    best_model_state = {
                        'defect_classifier': copy.deepcopy(
                            self.defect_classifier.state_dict()
                        ),
                        'optimizer': copy.deepcopy(
                            optimizer.state_dict()
                        ),
                        'epoch': epoch,
                        'val_acc': val_acc
                    }
                else:
                    patience_counter += 1
            else:
                if train_acc > best_val_acc:
                    best_val_acc = train_acc
                    best_model_state = {
                        'defect_classifier': copy.deepcopy(
                            self.defect_classifier.state_dict()
                        ),
                        'optimizer': copy.deepcopy(
                            optimizer.state_dict()
                        ),
                        'epoch': epoch,
                        'train_acc': train_acc
                    }

            scheduler.step()

            # 打印信息
            if (epoch + 1) % 10 == 0 or epoch == 0:
                hard_ratio = hard_samples_count / train_total if train_total > 0 else 0
                status = "[Hard Mining]" if epoch >= loss_warmup_epochs else "[Warmup]"

                if val_loader:
                    print(f'{status} Epoch [{epoch + 1}/{epochs}] '
                          f'Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}%, '
                          f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%, '
                          f'Hard Samples: {hard_ratio:.1%}, Best: {best_val_acc:.2f}%')
                else:
                    print(f'{status} Epoch [{epoch + 1}/{epochs}] '
                          f'Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}%, '
                          f'Hard Samples: {hard_ratio:.1%}')

            # 早停
            if val_loader and patience_counter >= patience:
                print(f'Early stopping at epoch {epoch + 1}')
                print(f'Best validation accuracy: {best_val_acc:.2f}%')
                break

        if best_model_state:
            self.defect_classifier.load_state_dict(best_model_state['defect_classifier'])
            print(f"Best model from epoch {best_model_state['epoch'] + 1} loaded")

            self.save_stage2_checkpoint(
                save_dir=self.model_dir if hasattr(self, 'model_dir') else "./models",
                filename_prefix=f"{getattr(self, 'category', 'unknown')}_stage2",
                extra_info={
                    'epoch': best_model_state.get('epoch'),
                    'val_acc': best_model_state.get('val_acc'),
                    'train_acc': best_model_state.get('train_acc'),
                }
            )

        return best_val_acc

    def diagnose_model_state(model):

        print(f"1. 缺陷类别数量: {model.num_defect_classes}")
        print(f"   类别列表: {model.defect_classes}")

        if hasattr(model, 'defect_classifier') and model.defect_classifier:
            classifier_type = type(model.defect_classifier).__name__
            print(f"\n2. 分类器类型: {classifier_type}")

            if classifier_type == "HierarchicalDefectClassifier":
                print(f"   层次结构: {model.defect_classifier.hierarchy}")

                covered = set()
                for fine_classes in model.defect_classifier.hierarchy.values():
                    covered.update(fine_classes)

                missing = set(model.defect_classes) - covered
                if missing:
                    print(f" 未覆盖的类别: {missing}")
                else:
                    print(f" 所有类别已覆盖")

            total_params = sum(p.numel() for p in model.defect_classifier.parameters())
            trainable_params = sum(p.numel() for p in model.defect_classifier.parameters() if p.requires_grad)
            print(f"\n3. 参数统计:")
            print(f"   总参数: {total_params:,}")
            print(f"   可训练: {trainable_params:,}")

        print(f"\n4. 计算设备: {model.device}")

        print("=" * 40)

    def _validate_stage2_with_loss(self, val_loader, criterion):
        self.defect_classifier.eval()

        old_use_aug = self.use_feature_augmentation
        self.use_feature_augmentation = False

        val_loss = 0.0
        correct = 0
        total = 0

        try:
            with torch.no_grad():
                for batch in val_loader:
                    try:
                        if isinstance(batch, dict) and 'patch_features' in batch:
                            patch_features = batch['patch_features'].to(self.device)
                            labels = batch.get('label', batch.get('defect_idx', None))

                            if labels is not None:
                                if not torch.is_tensor(labels):
                                    labels = torch.tensor(labels, device=self.device, dtype=torch.long)
                                else:
                                    labels = labels.to(self.device).long()

                            logits = self.defect_classifier(patch_features)

                            if len(logits.shape) == 2 and len(labels.shape) == 1:
                                loss = criterion(logits, labels)
                                predictions = torch.argmax(logits, dim=1)
                                total += labels.size(0)
                                correct += predictions.eq(labels).sum().item()
                            else:
                                batch_size, max_patches = patch_features.shape[0], patch_features.shape[1]
                                if len(logits.shape) == 3:
                                    logits_reshaped = logits.view(-1, logits.shape[-1])
                                    labels_expanded = labels.unsqueeze(1).expand(-1, max_patches).contiguous().view(-1)
                                else:
                                    logits_reshaped = logits
                                    labels_expanded = labels

                                loss = criterion(logits_reshaped, labels_expanded)
                                predictions = torch.argmax(logits_reshaped, dim=1)
                                total += labels_expanded.size(0)
                                correct += predictions.eq(labels_expanded).sum().item()

                            val_loss += loss.item()

                    except Exception as e:
                        print(f"验证时出错: {e}")
                        continue
        finally:
            self.use_feature_augmentation = old_use_aug

        avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0
        accuracy = 100. * correct / total if total > 0 else 0.0

        return accuracy, avg_val_loss