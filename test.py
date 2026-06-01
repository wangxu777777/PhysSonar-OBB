import os
import sys
# 确保能找到你的 ultralytics 目录
sys.path.insert(0, os.path.abspath('./ultralytics'))
from ultralytics import YOLO

# 1. 设置你训练好的模型权重路径
model_path = 'runs/best (2).pt' 

# 2. 加载模型
model = YOLO(model_path)

# 3. 执行测试集评估
print("🚀 开始在测试集上进行评估...")
results = model.val(
    data='uatd_obb.yaml',    # 数据集配置文件
    split='test',            # 指定使用 test 部分（而不是 val）
    task='obb',              # 明确是旋转框任务
    imgsz=640,               # 保持与训练一致的分辨率
    batch=16,
    conf=0.001,              # 评估时的置信度阈值
    iou=0.6,                 # NMS 的 IOU 阈值
    save_json=True,          # 如果需要提交结果，可以保存 json
    plots=True               # 生成 PR 曲线、混淆矩阵等图表
)

# 4. 打印核心指标
print("\n" + "="*30)
print(f"🏆 测试集 mAP50: {results.obb.map50:.4f}")
print(f"🏆 测试集 mAP50-95: {results.obb.map:.4f}")
print(f"🏆 Precision: {results.obb.mp:.4f}")
print(f"🏆 Recall: {results.obb.mr:.4f}")
print("="*30)