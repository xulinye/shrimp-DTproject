from ultralytics import YOLO
import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

# import torch
# print(torch.cuda.is_available())
# print(torch.cuda.device_count())


# model = YOLO("yolov8n.pt")  # 加载预训练模型（建议用于训练）


# model = YOLO("yolov8n_bifpn2.yaml")
#model = YOLO("yolov8n_Allacmixbifpn.yaml")  # 从头开始构建新模型
# model = YOLO("yolov8n.yaml") 
# model = YOLO("yolov8n_befsppf.yaml")
# model = YOLO("yolov8n_acmix.yaml")
model = YOLO("yolov8n_acmixbifpn.yaml")
# model = YOLO("yolov8n_acmixbifpnC2fAll.yaml")
# model = YOLO("yolov8n_bifpn.yaml") 

# model = YOLO("yolov8m_acmixbifpn.yaml")
model.info()

# model.train(data='./normalAndScale.yaml', epochs=600, device=0, workers=0, batch=8, lr0=0.001,randomOcclud=0)
model.train(data='./normalAndScale.yaml', epochs=600, device=0, workers=0, batch=8, lr0=0.01) # 训练模型,randomOcclud=0 , mosaic=0.0, mixup=0.0
# print(model.model.names)

# # 模型评估
# model = YOLO('../runs/detect/train5/weights/best.pt')
# metrics = model.val(split='test',workers=0)  # model.val(data='./myData.yamls)
