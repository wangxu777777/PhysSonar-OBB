import os
import sys

sys.path.insert(0, os.path.abspath('./ultralytics'))
from ultralytics import YOLO


def main():
    # =========================================================================
    # 1. 实验总体配置区
    # =========================================================================
    DATASET_CHOICE = 'SCTD'  # 可选: 'SIMD' 或 'UATD'

    if DATASET_CHOICE == 'SIMD':
        data_yaml   = 'simd_obb.yaml'
        model_yaml  = 'ultralytics/ultralytics/cfg/models/yolo26-sonar-obb-simd.yaml'  # ✅ 指向修复后的配置
        project_dir = 'Sonar_Ablation_Research'
        exp_name    = 'simdOurs_Sonar_OBB_v2'
    elif DATASET_CHOICE == 'UATD':
        data_yaml   = 'uatd_obb.yaml'
        model_yaml  = 'ultralytics/ultralytics/cfg/models/yolo26-sonar-obb-uatd.yaml'  # ✅ 指向修复后的配置
        project_dir = 'UATD_Ablation'
        exp_name    = 'uatdExp_yolo26_sonar_obb_v2'
    elif DATASET_CHOICE == 'MDFLS':
        data_yaml   = 'mdfls_obb.yaml'
        model_yaml  = 'ultralytics/ultralytics/cfg/models/yolo26-sonar-obb-mdfls.yaml'  # ✅ 指向修复后的配置
        project_dir = 'MDFLS_Ablation'
        exp_name    = 'mdflsExp_yolo26_sonar_obb_v2'
    elif DATASET_CHOICE == 'SCTD':
        data_yaml   = 'sctd_obb.yaml'
        model_yaml  = 'ultralytics/ultralytics/cfg/models/yolo26-sonar-obb-sctd.yaml'  # ✅ 指向修复后的配置
        project_dir = 'SCTD_Ablation'
        exp_name    = 'sctdExp_yolo26_sonar_obb_v2'
    else:
        raise ValueError("不支持的数据集，请选择 'SIMD' 或 'UATD'")

    print(f"\n{'='*60}")
    print(f"正在启动 【{DATASET_CHOICE}】 数据集实验 (修复版 v2)")
    print(f"数据配置: {data_yaml}")
    print(f"模型结构: {model_yaml}")
    print(f"{'='*60}\n")

    # =========================================================================
    # 2. 初始化模型
    # =========================================================================
    model = YOLO(model_yaml)

    # =========================================================================
    # 3. 核心训练区
    # =========================================================================
    # 超参数修改说明：
    #   - box: 7.5 → 5.0    (降低定位损失权重，让分类和角度损失有更多话语权)
    #   - cls: 0.5 → 1.0    (提升分类损失，只有2类但需要高置信区分)
    #   - angle: 1.5 → 2.0  (OBB任务中角度预测非常关键，适当提权)
    #   - mixup: 0 → 0.1    (轻度mixup模拟声纳噪声叠加，不破坏声影关系)
    #   - hsv_v: 增加亮度扰动模拟不同海底反射条件
    # =========================================================================
    print(f"--- 开始 {DATASET_CHOICE} 数据集的训练 ---")
    results = model.train(
        data          = data_yaml,
        task          = 'obb',
        epochs        = 600,
        patience      = 100,        # ✅ 50→80，给模型更多收敛时间（声纳数据量通常较小）
        imgsz         = 640,
        batch         = 16,
        device        = 0,
        project       = project_dir,
        name          = f'{exp_name}_Train',
        save          = True,

        # -----------------------------------------------------------------
        # 学习率调度
        # -----------------------------------------------------------------
        cos_lr        = True,
        lrf           = 0.01,

        # -----------------------------------------------------------------
        # 优化器与正则化
        # -----------------------------------------------------------------
        optimizer     = 'AdamW',
        lr0           = 0.0005,
        weight_decay  = 0.05,
        warmup_epochs = 5.0,       # ✅ 3→5，更长的warmup让自定义模块参数稳定初始化

        # -----------------------------------------------------------------
        # ✅ 损失权重修正 (核心调整)
        # -----------------------------------------------------------------
        box           = 5.0,       # ✅ 7.5→5.0  回归损失降权，避免过度主导
        angle         = 2.0,       # ✅ 1.5→2.0  OBB角度提权
        dfl           = 1.5,       # 保持不变
        cls           = 2.0,       # ✅ 0.5→1.0-1.5  分类损失提权，提升Precision

        # -----------------------------------------------------------------
        # ✅ 数据增强 (声纳定制 v2)
        # -----------------------------------------------------------------
        augment       = True,
        mosaic        = 0.0,       # 必须=0，不能切断声影连续性
        degrees       = 5.0,       # 小角度旋转
        scale         = 0.2,       # 适度缩放
        fliplr        = 0.5,       # 允许左右翻转(模拟不同航向)
        flipud        = 0.0,       # 禁止上下翻转(声影物理约束)
        mixup         = 0.0,       # ✅ 新增：轻度mixup模拟声纳噪声叠加0.1-0.0
        hsv_v         = 0.3,       # ✅ 新增：亮度扰动模拟不同海底反射
        hsv_s         = 0.2,       # ✅ 新增：饱和度扰动
        hsv_h         = 0.0,       # 声纳灰度图无需色调扰动
        translate     = 0.1,       # ✅ 新增：轻微平移增强
        erasing       = 0.05,       # ✅ 新增：随机擦除模拟声纳盲区/噪声斑块
        # fl_gamma      = 1.5,
    )

    # =========================================================================
    # 4. 独立测试集评估
    # =========================================================================
    print(f"\n正在对 {DATASET_CHOICE} 进行【独立测试集】OBB 评估...")
    test_results = model.val(
        data    = data_yaml,
        split   = 'test',
        task    = 'obb',
        conf    = 0.25,
        plots   = True
    )

    # =========================================================================
    # 5. 打印最终成绩单
    # =========================================================================
    print("\n" + "*"*60)
    print(f"{DATASET_CHOICE} 独立测试集最终成绩 (OBB):")
    try:
        print(f"mAP50:      {test_results.obb.map50:.4f}")
        print(f"mAP50-95:   {test_results.obb.map:.4f}")
        print(f"Precision:  {test_results.obb.mp:.4f}")
        print(f"Recall:     {test_results.obb.mr:.4f}")
    except AttributeError:
        print("请直接查看 runs 目录下的 results.csv")
    print("*"*60 + "\n")


if __name__ == '__main__':
    main()