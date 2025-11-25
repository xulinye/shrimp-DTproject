import cv2
import numpy as np
import random
import matplotlib.pyplot as plt

def random_erasure(image, bboxes, iou_threshold):
    # 初始化
    I = image
    B = bboxes
    threshold = iou_threshold
    
    # 复制图像
    I_prime = I.copy()
    
    # 初始化掩码
    M = np.ones(I.shape[:2], dtype=np.uint8)
    
    # 随机选择检测框
    n = random.randint(1, len(B))
    selected_boxes = random.sample(B, min(n, len(B)))
    
    # 辅助函数：计算IoU
    def compute_iou(box1, box2):
        box1 = [box1[0] - 1/2* box1[2], box1[1] - 1/2*box1[3], box1[0] + 1/2* box1[2], box1[1] + 1/2*box1[3]]
        box2 = [box2[0] - 1/2* box2[2], box2[1] - 1/2*box2[3], box2[0] + 1/2* box2[2], box2[1] + 1/2*box2[3]]

        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        inter_area = max(0, x2 - x1) * max(0, y2 - y1)
        
        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
        
        union_area = box1_area + box2_area - inter_area
        
        iou = inter_area / float(union_area)
        return iou
    
    # 循环处理每个选中的检测框
    for box in selected_boxes:
        x, y, w, h = box
        
        # 随机选择一个位置（左、右、上、下）
        position = random.choice(['left', 'right', 'top', 'bottom'])
        # 随机选择遮挡区域大小
        area = random.choice([1/3, 1/4, 1/5, 1/6])
        
        # 确认遮挡区域在整张图片中的位置
        if position == 'left':
            crop_w = int(area * w)
            crop_x = max(0, x - 1/2*(w-crop_w))
            crop_bbox = (crop_x, y, crop_w, h)
        elif position == 'right':
            crop_w = int(area * w)
            crop_x = min(I_prime.shape[1], x + 1/2*(w-crop_w))
            crop_bbox = (crop_x, y, crop_w, h)
        elif position == 'top':
            crop_h = int(area * h)
            crop_y = max(0, y - 1/2*(h-crop_h))
            crop_bbox = (x, crop_y, w, crop_h)
        else:  # bottom
            crop_h = int(area * h)
            crop_y = min(I_prime.shape[0], y + 1/2*(h-crop_h))
            crop_bbox = (x, crop_y, w, crop_h)
        
        crop_x, crop_y, crop_w, crop_h = crop_bbox
        print("num",n, position, "w",crop_w, "h",crop_h)
        
        # 随机裁剪背景块
        while True:
            # 随机选择一个位置，从中裁剪出一个宽度为 crop_w 的图像
            bg_x = random.randint(0, I.shape[1] - crop_w)  # 确保补丁不会超出图像的右边界
            bg_y = random.randint(0, I.shape[0] - crop_h)
            
            # bg_x,bg_y:左上角坐标 -> xcenter,ycenter,w,h
            bg_box = [bg_x+1/2*crop_w, bg_y+1/2*crop_h, crop_w, crop_h]
            
            # 确保裁剪的背景块与当前帧中的任何检测框的IoU小于 threshold
            if all(compute_iou(bg_box, other_box) < threshold for other_box in B):
                break
        
        # 第一个索引对应于行（垂直位置），第二个索引对应于列（水平位置）
        # I[y1:y2,x1:x2]
        background_patch = I[bg_y:bg_y + crop_h, bg_x:bg_x + crop_w]
        
        # 替换并更新掩码
        if 0 <= crop_w < I.shape[1] and 0 <= crop_h < I.shape[0]:
            # 将中心点坐标 -> 左上角坐标
            crop_x1 = int(crop_x - 1/2*crop_w)
            crop_y1 = int(crop_y - 1/2*crop_h)

            # print(I_prime.shape, background_patch.shape)
            I_prime[crop_y1:crop_y1 + crop_h, crop_x1:crop_x1 + crop_w] = background_patch
            M[crop_y1:crop_y1 + crop_h, crop_x1:crop_x1 + crop_w] = 0
    
    return I_prime, M

# 边框
def read_yolo_labels(txt_path, img_width, img_height):
    boxes = []
    with open(txt_path, 'r') as file:
        lines = file.readlines()
        for line in lines:
            parts = line.strip().split()
            class_id = int(parts[0])
            cx, cy, w, h = map(float, parts[1:])
            x = int(cx * img_width)
            y = int(cy * img_height)
            w = int(w * img_width)
            h = int(h * img_height)
            boxes.append((x, y, w, h))
    return boxes

image = cv2.imread(r'mydataScale_Down\images\0 (1)_copy5.jpg')
img_height, img_width = image.shape[:2]
iou_threshold = 0.3
bboxes = read_yolo_labels(r'mydataScale_Down\labels\0 (1)_copy5.txt', img_width, img_height)

augmented_img, mask = random_erasure(image, bboxes, iou_threshold)

for box in bboxes:
    x1,y1,x2,y2 = [box[0] - 1/2* box[2], box[1] - 1/2*box[3], box[0] + 1/2* box[2], box[1] + 1/2*box[3]]
    cv2.rectangle(augmented_img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)  # 绘制检测框

# 显示结果图片
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.title('Augmented Frame')
plt.imshow(cv2.cvtColor(augmented_img, cv2.COLOR_BGR2RGB))
plt.axis('off')

plt.subplot(1, 2, 2)
plt.title('Mask')
plt.imshow(mask, cmap='gray')
plt.axis('off')

plt.show()
