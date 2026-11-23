"""Anomaly metrics."""
import cv2
import numpy as np
from sklearn import metrics


def compute_imagewise_retrieval_metrics(
    anomaly_prediction_weights, anomaly_ground_truth_labels
):
    """
    Computes retrieval statistics (AUROC, FPR, TPR).

    Args:
        anomaly_prediction_weights: [np.array or list] [N] Assignment weights
                                    per image. Higher indicates higher
                                    probability of being an anomaly.
        anomaly_ground_truth_labels: [np.array or list] [N] Binary labels - 1
                                    if image is an anomaly, 0 if not.
    """
    fpr, tpr, thresholds = metrics.roc_curve(
        anomaly_ground_truth_labels, anomaly_prediction_weights
    )
    auroc = metrics.roc_auc_score(
        anomaly_ground_truth_labels, anomaly_prediction_weights
    )
    
    precision, recall, _ = metrics.precision_recall_curve(
        anomaly_ground_truth_labels, anomaly_prediction_weights
    )
    auc_pr = metrics.auc(recall, precision)
    
    return {"auroc": auroc, "fpr": fpr, "tpr": tpr, "threshold": thresholds}


'''def compute_pixelwise_retrieval_metrics(anomaly_segmentations, ground_truth_masks):
    """
    Computes pixel-wise statistics (AUROC, FPR, TPR) for anomaly segmentations
    and ground truth segmentation masks.

    Args:
        anomaly_segmentations: [list of np.arrays or np.array] [NxHxW] Contains
                                generated segmentation masks.
        ground_truth_masks: [list of np.arrays or np.array] [NxHxW] Contains
                            predefined ground truth segmentation masks
    """
    if isinstance(anomaly_segmentations, list):
        anomaly_segmentations = np.stack(anomaly_segmentations)
    if isinstance(ground_truth_masks, list):
        ground_truth_masks = np.stack(ground_truth_masks)

    flat_anomaly_segmentations = anomaly_segmentations.ravel()
    flat_ground_truth_masks = ground_truth_masks.ravel()

    fpr, tpr, thresholds = metrics.roc_curve(
        flat_ground_truth_masks.astype(int), flat_anomaly_segmentations
    )
    auroc = metrics.roc_auc_score(
        flat_ground_truth_masks.astype(int), flat_anomaly_segmentations
    )

    precision, recall, thresholds = metrics.precision_recall_curve(
        flat_ground_truth_masks.astype(int), flat_anomaly_segmentations
    )
    F1_scores = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0,
    )

    optimal_threshold = thresholds[np.argmax(F1_scores)]
    predictions = (flat_anomaly_segmentations >= optimal_threshold).astype(int)
    fpr_optim = np.mean(predictions > flat_ground_truth_masks)
    fnr_optim = np.mean(predictions < flat_ground_truth_masks)

    return {
        "auroc": auroc,
        "fpr": fpr,
        "tpr": tpr,
        "optimal_threshold": optimal_threshold,
        "optimal_fpr": fpr_optim,
        "optimal_fnr": fnr_optim,
    }'''
def compute_pixelwise_retrieval_metrics(anomaly_segmentations, ground_truth_masks):
    """
    Computes pixel-wise retrieval metrics for anomaly segmentation.

    Args:
        anomaly_segmentations:
            anomaly maps, shape [N,H,W] or [N,1,H,W] or [N,H,W,1].
            Higher score means more anomalous.

        ground_truth_masks:
            GT masks, shape [N,H,W] or [N,1,H,W] or [N,H,W,1].
            Values can be 0/1 or 0/255. This function will binarize masks.

    Returns:
        dict with:
            auroc, fpr, tpr, optimal_threshold, optimal_fpr, optimal_fnr
    """
    import numpy as np
    from sklearn import metrics

    # ---------- 1. 转成 numpy ----------
    if isinstance(anomaly_segmentations, list):
        anomaly_segmentations = np.stack(anomaly_segmentations)
    if isinstance(ground_truth_masks, list):
        ground_truth_masks = np.stack(ground_truth_masks)

    anomaly_segmentations = np.asarray(anomaly_segmentations, dtype=np.float32)
    ground_truth_masks = np.asarray(ground_truth_masks)

    # ---------- 2. 统一 anomaly map shape ----------
    if anomaly_segmentations.ndim == 4 and anomaly_segmentations.shape[1] == 1:
        anomaly_segmentations = anomaly_segmentations[:, 0]
    if anomaly_segmentations.ndim == 4 and anomaly_segmentations.shape[-1] == 1:
        anomaly_segmentations = anomaly_segmentations[..., 0]

    # ---------- 3. 统一 mask shape ----------
    if ground_truth_masks.ndim == 4 and ground_truth_masks.shape[1] == 1:
        ground_truth_masks = ground_truth_masks[:, 0]
    if ground_truth_masks.ndim == 4 and ground_truth_masks.shape[-1] == 1:
        ground_truth_masks = ground_truth_masks[..., 0]

    if anomaly_segmentations.ndim != 3:
        raise ValueError(
            f"anomaly_segmentations should be [N,H,W], but got {anomaly_segmentations.shape}"
        )

    if ground_truth_masks.ndim != 3:
        raise ValueError(
            f"ground_truth_masks should be [N,H,W], but got {ground_truth_masks.shape}"
        )

    if anomaly_segmentations.shape != ground_truth_masks.shape:
        raise ValueError(
            f"Shape mismatch: anomaly map {anomaly_segmentations.shape}, "
            f"GT mask {ground_truth_masks.shape}"
        )

    # ---------- 4. mask 强制二值化 ----------
    ground_truth_masks = (ground_truth_masks > 0).astype(np.uint8)

    # ---------- 5. 拉平成 pixel-level ----------
    flat_scores = anomaly_segmentations.ravel()
    flat_masks = ground_truth_masks.ravel().astype(np.uint8)

    # ---------- 6. 基础合法性检查 ----------
    if np.isnan(flat_scores).any() or np.isinf(flat_scores).any():
        raise ValueError("anomaly_segmentations contains NaN or Inf values.")

    unique_labels = np.unique(flat_masks)
    if len(unique_labels) < 2:
        # 没有正负像素时 AUROC 没有数学意义
        return {
            "auroc": 0.0,
            "fpr": np.array([0.0, 1.0]),
            "tpr": np.array([0.0, 1.0]),
            "optimal_threshold": float(np.max(flat_scores)) if flat_scores.size > 0 else 0.0,
            "optimal_fpr": 0.0,
            "optimal_fnr": 0.0,
        }

    # ---------- 7. P-AUROC ----------
    fpr, tpr, thresholds = metrics.roc_curve(flat_masks, flat_scores)
    auroc = metrics.roc_auc_score(flat_masks, flat_scores)

    # ---------- 8. 计算最佳阈值，修复 precision_recall_curve 长度问题 ----------
    precision, recall, pr_thresholds = metrics.precision_recall_curve(
        flat_masks,
        flat_scores
    )

    f1_scores = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0,
    )

    if len(pr_thresholds) > 0:
        # precision/recall/f1 比 thresholds 多 1 个元素，所以这里用 f1_scores[:-1]
        best_idx = np.argmax(f1_scores[:-1])
        optimal_threshold = pr_thresholds[best_idx]
    else:
        optimal_threshold = 0.5

    predictions = (flat_scores >= optimal_threshold).astype(np.uint8)

    # 注意：这里的 optimal_fpr / optimal_fnr 只是辅助诊断，不是标准 ROC 曲线里的 FPR/FNR
    normal_pixels = flat_masks == 0
    anomaly_pixels = flat_masks == 1

    if normal_pixels.sum() > 0:
        fpr_optim = np.logical_and(predictions == 1, normal_pixels).sum() / normal_pixels.sum()
    else:
        fpr_optim = 0.0

    if anomaly_pixels.sum() > 0:
        fnr_optim = np.logical_and(predictions == 0, anomaly_pixels).sum() / anomaly_pixels.sum()
    else:
        fnr_optim = 0.0

    return {
        "auroc": float(auroc),
        "fpr": fpr,
        "tpr": tpr,
        "optimal_threshold": float(optimal_threshold),
        "optimal_fpr": float(fpr_optim),
        "optimal_fnr": float(fnr_optim),
    }

import pandas as pd
from skimage import measure
'''def compute_pro(masks, amaps, num_th=200):

    df = pd.DataFrame([], columns=["pro", "fpr", "threshold"])
    binary_amaps = np.zeros_like(amaps, dtype=bool)

    min_th = amaps.min()
    max_th = amaps.max()
    delta = (max_th - min_th) / num_th

    k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    for th in np.arange(min_th, max_th, delta):
        binary_amaps[amaps <= th] = 0
        binary_amaps[amaps > th] = 1

        pros = []
        for binary_amap, mask in zip(binary_amaps, masks):
            binary_amap = cv2.dilate(binary_amap.astype(np.uint8), k)
            for region in measure.regionprops(measure.label(mask)):
                axes0_ids = region.coords[:, 0]
                axes1_ids = region.coords[:, 1]
                tp_pixels = binary_amap[axes0_ids, axes1_ids].sum()
                pros.append(tp_pixels / region.area)

        inverse_masks = 1 - masks
        fp_pixels = np.logical_and(inverse_masks, binary_amaps).sum()
        fpr = fp_pixels / inverse_masks.sum()

        #df = df.append({"pro": np.mean(pros), "fpr": fpr, "threshold": th}, ignore_index=True)
        df = pd.concat([df, pd.DataFrame([{"pro": np.mean(pros), "fpr": fpr, "threshold": th}])], ignore_index=True)

    # Normalize FPR from 0 ~ 1 to 0 ~ 0.3
    df = df[df["fpr"] < 0.3]
    df["fpr"] = df["fpr"] / df["fpr"].max()

    pro_auc = metrics.auc(df["fpr"], df["pro"])
    return pro_auc'''
def compute_pro(masks, amaps, num_th=200, fpr_limit=0.3):
    import numpy as np
    from skimage import measure
    from sklearn import metrics

    masks = (np.asarray(masks) > 0).astype(np.uint8)
    amaps = np.asarray(amaps, dtype=np.float32)

    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    if amaps.ndim == 4 and amaps.shape[1] == 1:
        amaps = amaps[:, 0]

    assert masks.shape == amaps.shape, f"mask shape {masks.shape} != amap shape {amaps.shape}"

    min_th = float(amaps.min())
    max_th = float(amaps.max())

    if max_th - min_th < 1e-12:
        return 0.0

    inverse_masks = 1 - masks
    normal_area = inverse_masks.sum()
    if normal_area == 0:
        return 0.0

    records = []

    # 从高阈值到低阈值，FPR 通常逐渐增大
    thresholds = np.linspace(max_th, min_th, num_th)

    for th in thresholds:
        binary_amaps = (amaps > th).astype(np.uint8)

        pros = []
        for binary_amap, mask in zip(binary_amaps, masks):
            labeled_mask = measure.label(mask)
            regions = measure.regionprops(labeled_mask)

            for region in regions:
                coords = region.coords
                tp_pixels = binary_amap[coords[:, 0], coords[:, 1]].sum()
                pros.append(tp_pixels / region.area)

        if len(pros) == 0:
            continue

        fp_pixels = np.logical_and(inverse_masks, binary_amaps).sum()
        fpr = fp_pixels / normal_area
        pro = np.mean(pros)

        records.append((fpr, pro))

    if len(records) == 0:
        return 0.0

    records = sorted(records, key=lambda x: x[0])
    fprs = np.array([r[0] for r in records])
    pros = np.array([r[1] for r in records])

    # 只取 fpr <= 0.3 的部分
    keep = fprs <= fpr_limit
    if keep.sum() == 0:
        return 0.0

    fprs_keep = fprs[keep]
    pros_keep = pros[keep]

    # 补起点
    if fprs_keep[0] > 0:
        fprs_keep = np.insert(fprs_keep, 0, 0.0)
        pros_keep = np.insert(pros_keep, 0, pros_keep[0])

    # 补 fpr_limit 边界点
    if fprs_keep[-1] < fpr_limit:
        if fprs[-1] >= fpr_limit:
            pro_at_limit = np.interp(fpr_limit, fprs, pros)
        else:
            pro_at_limit = pros_keep[-1]

        fprs_keep = np.append(fprs_keep, fpr_limit)
        pros_keep = np.append(pros_keep, pro_at_limit)

    return metrics.auc(fprs_keep, pros_keep) / fpr_limit



# 在metrics.py末尾添加以下函数

def calculate_detailed_metrics(predictions, labels, class_names=None):
    """
    计算详细的分类指标

    Args:
        predictions: 预测标签 [N]
        labels: 真实标签 [N]
        class_names: 类别名称列表

    Returns:
        metrics: 指标字典
    """
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        confusion_matrix
    )

    # 基础指标
    accuracy = accuracy_score(labels, predictions) * 100

    # 宏平均指标
    precision_macro = precision_score(labels, predictions, average='macro', zero_division=0) * 100
    recall_macro = recall_score(labels, predictions, average='macro', zero_division=0) * 100
    f1_macro = f1_score(labels, predictions, average='macro', zero_division=0) * 100

    # 加权平均指标
    precision_weighted = precision_score(labels, predictions, average='weighted', zero_division=0) * 100
    recall_weighted = recall_score(labels, predictions, average='weighted', zero_division=0) * 100
    f1_weighted = f1_score(labels, predictions, average='weighted', zero_division=0) * 100

    # 每类指标
    precision_per_class = precision_score(labels, predictions, average=None, zero_division=0) * 100
    recall_per_class = recall_score(labels, predictions, average=None, zero_division=0) * 100
    f1_per_class = f1_score(labels, predictions, average=None, zero_division=0) * 100

    # 混淆矩阵
    cm = confusion_matrix(labels, predictions)

    metrics = {
        'accuracy': accuracy,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'precision_weighted': precision_weighted,
        'recall_weighted': recall_weighted,
        'f1_weighted': f1_weighted,
        'precision_per_class': precision_per_class.tolist(),
        'recall_per_class': recall_per_class.tolist(),
        'f1_per_class': f1_per_class.tolist(),
        'confusion_matrix': cm.tolist()
    }

    return metrics


def print_comparison_table(results_dict, metric='accuracy'):
    """
    打印方法对比表格

    Args:
        results_dict: {method_name: results}
        metric: 对比的指标名称
    """
    print(f"\n{'=' * 90}")
    print(f"Method Comparison - {metric.upper()}")
    print(f"{'=' * 90}")
    print(f"{'Method':<40} | {metric.capitalize():>10} | Rank")
    print(f"{'-' * 90}")

    # 按指标值排序
    sorted_methods = sorted(
        results_dict.items(),
        key=lambda x: x[1].get(metric, 0),
        reverse=True
    )

    for rank, (method_name, results) in enumerate(sorted_methods, 1):
        value = results.get(metric, 0)
        print(f"{method_name:<40} | {value:>9.2f}% | #{rank}")

    print(f"{'=' * 90}\n")


def save_comparison_results(results_dict, save_path='./models/baselines/comparison_results.json'):
    """保存对比实验结果"""
    import json
    import os
    from datetime import datetime

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # 转换numpy类型为Python原生类型
    def convert_types(obj):
        import numpy as np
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

    results_serializable = convert_types(results_dict)
    results_serializable['timestamp'] = datetime.now().isoformat()

    with open(save_path, 'w') as f:
        json.dump(results_serializable, f, indent=2)

    print(f"✓ Comparison results saved to {save_path}")


# ============================================================
# 简化版详细指标输出 - 添加到 metrics.py 末尾
# ============================================================

def print_detailed_metrics_simple(metrics_dict, model_name='Model', class_names=None):
    """
    简洁打印详细分类指标

    Args:
        metrics_dict: calculate_detailed_metrics返回的字典
        model_name: 模型名称
        class_names: 类别名称列表
    """
    print(f"\n{'=' * 100}")
    print(f"Detailed Metrics: {model_name}")
    print(f"{'=' * 100}")

    # 总体指标
    print(f"\nOverall Metrics:")
    print(f"  Accuracy:          {metrics_dict['accuracy']:.2f}%")
    print(f"  Precision (Macro): {metrics_dict['precision_macro']:.2f}%")
    print(f"  Recall (Macro):    {metrics_dict['recall_macro']:.2f}%")
    print(f"  F1-Score (Macro):  {metrics_dict['f1_macro']:.2f}%")

    # 每类指标
    if class_names is not None:
        print(f"\nPer-Class Metrics:")
        print(f"{'Class':<25} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
        print("-" * 65)

        for i, class_name in enumerate(class_names):
            prec = metrics_dict['precision_per_class'][i]
            rec = metrics_dict['recall_per_class'][i]
            f1 = metrics_dict['f1_per_class'][i]
            print(f"{class_name:<25} {prec:>6.2f}%      {rec:>6.2f}%      {f1:>6.2f}%")

    # 混淆矩阵
    print(f"\nConfusion Matrix:")
    cm = np.array(metrics_dict['confusion_matrix'])

    if class_names is not None and len(class_names) <= 10:
        # 如果类别不多，打印带标签的混淆矩阵
        print(f"{'':>10}", end='')
        for name in class_names:
            print(f"{name[:8]:>10}", end='')
        print()

        for i, name in enumerate(class_names):
            print(f"{name[:8]:>10}", end='')
            for j in range(len(class_names)):
                print(f"{cm[i][j]:>10d}", end='')
            print()
    else:
        # 类别太多，只打印数组
        print(cm)

    print(f"{'=' * 100}\n")


def print_comparison_summary(all_results, category):
    """
    打印所有方法的对比总结

    Args:
        all_results: {model_name: results_dict}
        category: 类别名称
    """
    print(f"\n{'=' * 120}")
    print(f"COMPARISON SUMMARY - {category}")
    print(f"{'=' * 120}")
    print(f"{'Model':<40} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
    print("-" * 120)

    # 固定顺序
    fixed_order = [
        'Your Patch-Based Method',
        'End-to-End ResNet18',
        'End-to-End ResNet50',
        'End-to-End ViT-Base',
        'End-to-End EfficientNet-B4',
        'Global Feature MLP'
    ]

    for method_name in fixed_order:
        if method_name in all_results:
            result = all_results[method_name]

            if 'detailed_metrics' in result:
                metrics = result['detailed_metrics']
                acc = metrics.get('accuracy', 0)
                prec = metrics.get('precision_macro', 0)
                rec = metrics.get('recall_macro', 0)
                f1 = metrics.get('f1_macro', 0)

                print(f"{method_name:<40} {acc:>6.2f}%     {prec:>6.2f}%     {rec:>6.2f}%     {f1:>6.2f}%")
            elif 'test_accuracy' in result:
                acc = result['test_accuracy']
                print(f"{method_name:<40} {acc:>6.2f}%     {'N/A':>9}    {'N/A':>9}    {'N/A':>9}")

    print("=" * 120)

    # 找出最佳方法
    best_method = None
    best_acc = 0

    for method_name, result in all_results.items():
        if 'detailed_metrics' in result:
            acc = result['detailed_metrics'].get('accuracy', 0)
        elif 'test_accuracy' in result:
            acc = result['test_accuracy']
        else:
            acc = 0

        if acc > best_acc:
            best_acc = acc
            best_method = method_name

    if best_method:
        print(f"\n🏆 Best Method: {best_method} (Accuracy: {best_acc:.2f}%)")

    print()


def save_all_metrics_to_json(all_results, save_path):
    """
    保存所有方法的详细指标到JSON

    Args:
        all_results: {model_name: results_dict}
        save_path: 保存路径
    """
    import json
    import os
    from datetime import datetime

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # 整理数据
    output = {
        'timestamp': datetime.now().isoformat(),
        'methods': {}
    }

    for method_name, result in all_results.items():
        method_data = {
            'backbone': result.get('backbone', 'N/A'),
            'test_accuracy': result.get('test_accuracy', 0)
        }

        if 'detailed_metrics' in result:
            metrics = result['detailed_metrics']
            method_data['metrics'] = {
                'accuracy': metrics.get('accuracy', 0),
                'precision_macro': metrics.get('precision_macro', 0),
                'recall_macro': metrics.get('recall_macro', 0),
                'f1_macro': metrics.get('f1_macro', 0),
                'precision_weighted': metrics.get('precision_weighted', 0),
                'recall_weighted': metrics.get('recall_weighted', 0),
                'f1_weighted': metrics.get('f1_weighted', 0)
            }

            # 每类指标
            if 'class_names' in result:
                class_names = result['class_names']
                method_data['per_class'] = []

                for i, class_name in enumerate(class_names):
                    method_data['per_class'].append({
                        'class': class_name,
                        'precision': float(metrics['precision_per_class'][i]),
                        'recall': float(metrics['recall_per_class'][i]),
                        'f1': float(metrics['f1_per_class'][i])
                    })

            # 混淆矩阵
            method_data['confusion_matrix'] = metrics['confusion_matrix']

        output['methods'][method_name] = method_data

    # 保存
    with open(save_path, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"✓ All metrics saved to {save_path}")


# 在你的 metrics.py 末尾添加以下 5 个新函数
# ⚠️ 不要重复添加已有的函数（calculate_detailed_metrics, print_detailed_metrics_simple 等）

def print_confusion_matrix_detailed(confusion_matrix, class_names=None, title='Confusion Matrix'):
    """
    详细打印混淆矩阵（表格格式）

    Args:
        confusion_matrix: 混淆矩阵 (numpy array or list)
        class_names: 类别名称列表
        title: 标题
    """
    import numpy as np

    cm = np.array(confusion_matrix)
    num_classes = cm.shape[0]

    print(f"\n{'=' * 100}")
    print(f"{title}")
    print(f"{'=' * 100}\n")

    # 打印表头
    print(f"{'Predicted':<15}", end='')
    if class_names is not None:
        for name in class_names:
            print(f"{name[:12]:>15}", end='')
    else:
        for i in range(num_classes):
            print(f"{'Class ' + str(i):<12}", end=''.rjust(15))
    print(f"{'Total':>15}")

    # 打印矩阵
    print("-" * 100)
    for i in range(num_classes):
        if class_names is not None:
            print(f"{'Actual ' + class_names[i][:6]:<15}", end='')
        else:
            print(f"{'Class ' + str(i):<15}", end='')

        row_sum = 0
        for j in range(num_classes):
            value = cm[i, j]
            print(f"{value:>15d}", end='')
            row_sum += value
        print(f"{row_sum:>15d}")

    # 打印合计行
    print("-" * 100)
    print(f"{'Total':<15}", end='')
    col_sums = cm.sum(axis=0)
    for j in range(num_classes):
        print(f"{col_sums[j]:>15d}", end='')
    print(f"{cm.sum():>15d}")

    print(f"\n{'=' * 100}\n")


def plot_and_save_confusion_matrix(confusion_matrix, class_names, save_path=None, title='Confusion Matrix'):
    """
    绘制并保存混淆矩阵热力图

    Args:
        confusion_matrix: 混淆矩阵
        class_names: 类别名称列表
        save_path: 保存路径（若为None则仅显示）
        title: 标题
    """
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        import numpy as np

        cm = np.array(confusion_matrix)

        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names,
                    cbar_kws={'label': 'Count'})

        plt.title(title, fontsize=14, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Confusion matrix saved to {save_path}")

        plt.show()
        plt.close()

    except ImportError:
        print("⚠ matplotlib/seaborn not available, skipping visualization")


def print_per_class_metrics_detailed(metrics_dict, class_names, title='Per-Class Metrics'):
    """
    详细打印每类指标

    Args:
        metrics_dict: calculate_detailed_metrics返回的字典
        class_names: 类别名称列表
        title: 标题
    """
    print(f"\n{'=' * 110}")
    print(f"{title}")
    print(f"{'=' * 110}\n")

    print(f"{'Class':<25} {'Precision':<15} {'Recall':<15} {'F1-Score':<15} {'Support':<12}")
    print("-" * 110)

    precision_per_class = metrics_dict['precision_per_class']
    recall_per_class = metrics_dict['recall_per_class']
    f1_per_class = metrics_dict['f1_per_class']
    cm = metrics_dict['confusion_matrix']

    # 计算每类样本数（support）
    support_per_class = [sum(row) for row in cm]

    for i, class_name in enumerate(class_names):
        prec = precision_per_class[i]
        rec = recall_per_class[i]
        f1 = f1_per_class[i]
        support = support_per_class[i]

        print(f"{class_name:<25} {prec:>10.2f}%      {rec:>10.2f}%      {f1:>10.2f}%      {support:>10d}")

    print("-" * 110)

    # 打印平均值
    avg_precision = sum(precision_per_class) / len(precision_per_class)
    avg_recall = sum(recall_per_class) / len(recall_per_class)
    avg_f1 = sum(f1_per_class) / len(f1_per_class)
    total_support = sum(support_per_class)

    print(
        f"{'Macro Average':<25} {avg_precision:>10.2f}%      {avg_recall:>10.2f}%      {avg_f1:>10.2f}%      {total_support:>10d}")
    print(f"\n{'=' * 110}\n")


def generate_classification_report(metrics_dict, class_names, model_name='Model', save_path=None):
    """
    生成完整的分类报告

    Args:
        metrics_dict: calculate_detailed_metrics返回的字典
        class_names: 类别名称列表
        model_name: 模型名称
        save_path: 保存路径（若为None则仅打印）

    Returns:
        report_str: 报告文本
    """
    import numpy as np
    import os

    report_lines = []

    report_lines.append(f"\n{'=' * 110}")
    report_lines.append(f"CLASSIFICATION REPORT - {model_name}")
    report_lines.append(f"{'=' * 110}\n")

    # 整体指标
    report_lines.append("=" * 50)
    report_lines.append("OVERALL METRICS")
    report_lines.append("=" * 50)
    report_lines.append(f"Accuracy:              {metrics_dict['accuracy']:.2f}%")
    report_lines.append(f"Precision (Macro):     {metrics_dict['precision_macro']:.2f}%")
    report_lines.append(f"Recall (Macro):        {metrics_dict['recall_macro']:.2f}%")
    report_lines.append(f"F1-Score (Macro):      {metrics_dict['f1_macro']:.2f}%")
    report_lines.append(f"Precision (Weighted):  {metrics_dict['precision_weighted']:.2f}%")
    report_lines.append(f"Recall (Weighted):     {metrics_dict['recall_weighted']:.2f}%")
    report_lines.append(f"F1-Score (Weighted):   {metrics_dict['f1_weighted']:.2f}%")
    report_lines.append("")

    # 每类指标
    report_lines.append("=" * 50)
    report_lines.append("PER-CLASS METRICS")
    report_lines.append("=" * 50)
    report_lines.append(f"{'Class':<25} {'Precision':<15} {'Recall':<15} {'F1-Score':<15}")
    report_lines.append("-" * 70)

    for i, class_name in enumerate(class_names):
        prec = metrics_dict['precision_per_class'][i]
        rec = metrics_dict['recall_per_class'][i]
        f1 = metrics_dict['f1_per_class'][i]
        report_lines.append(f"{class_name:<25} {prec:>10.2f}%      {rec:>10.2f}%      {f1:>10.2f}%")

    report_lines.append("")

    # 混淆矩阵摘要
    report_lines.append("=" * 50)
    report_lines.append("CONFUSION MATRIX")
    report_lines.append("=" * 50)
    line = f"{'Predicted ▶':<15}"
    for name in class_names:
        line += f"{name[:12]:>15}"
    line += f"{'Total':>15}"
    report_lines.append(line)

    cm = metrics_dict['confusion_matrix']
    for i, class_name in enumerate(class_names):
        line = f"Actual {class_name[:6]:<8}"
        row_sum = 0
        for j in range(len(class_names)):
            line += f"{cm[i][j]:>15d}"
            row_sum += cm[i][j]
        line += f"{row_sum:>15d}"
        report_lines.append(line)

    report_lines.append(f"\n{'=' * 110}\n")

    report_str = "\n".join(report_lines)

    # 打印
    print(report_str)

    # 保存
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write(report_str)
        print(f"✓ Classification report saved to {save_path}")

    return report_str


def export_metrics_to_csv(all_results, save_dir='./models/baselines/results'):
    """
    导出所有方法的对比结果到CSV

    Args:
        all_results: {model_name: results_dict}
        save_dir: 保存目录
    """
    import os
    import csv

    os.makedirs(save_dir, exist_ok=True)

    # 导出主要指标
    csv_path = os.path.join(save_dir, 'comparison_summary.csv')

    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)

        # 写表头
        headers = ['Method', 'Backbone', 'Accuracy', 'Precision', 'Recall', 'F1-Score']
        writer.writerow(headers)

        # 写数据
        for method_name, result in all_results.items():
            backbone = result.get('backbone', 'N/A')
            accuracy = result.get('test_accuracy', 0.0)

            if 'stage2_detailed_metrics' in result:
                metrics = result['stage2_detailed_metrics']
                precision = metrics.get('precision_macro', 0.0)
                recall = metrics.get('recall_macro', 0.0)
                f1 = metrics.get('f1_macro', 0.0)
            else:
                precision = recall = f1 = 0.0

            writer.writerow([method_name, backbone, f'{accuracy:.2f}',
                             f'{precision:.2f}', f'{recall:.2f}', f'{f1:.2f}'])

    print(f"✓ Comparison summary exported to {csv_path}")

    # 导出详细的每类指标
    for method_name, result in all_results.items():
        if 'stage2_detailed_metrics' in result:
            metrics = result['stage2_detailed_metrics']
            class_names = result.get('class_names', [])

            csv_path = os.path.join(save_dir, f'{method_name}_per_class.csv')

            with open(csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)

                headers = ['Class', 'Precision', 'Recall', 'F1-Score']
                writer.writerow(headers)

                for i, class_name in enumerate(class_names):
                    prec = metrics['precision_per_class'][i]
                    rec = metrics['recall_per_class'][i]
                    f1 = metrics['f1_per_class'][i]
                    writer.writerow([class_name, f'{prec:.2f}', f'{rec:.2f}', f'{f1:.2f}'])

            print(f"✓ Per-class metrics for {method_name} exported")