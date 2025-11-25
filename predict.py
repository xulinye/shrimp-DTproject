from ultralytics import YOLO
import os
import cv2
from tqdm import tqdm
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

model = YOLO('../runs/detect/train8/weights/best.pt')  # 加载预训练模型（建议用于训练）
preds = model.predict('testImg/image.png',save_txt=True,save=True)#conf=0.1, iou=0.4
