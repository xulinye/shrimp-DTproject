import matplotlib.pyplot as plt
import os
import cv2
from tqdm import tqdm
import numpy as np
from PIL import Image
import imgaug as ia
import torchvision.transforms as transforms
from imgaug import augmenters as iaa
from imgaug.augmentables.bbs import BoundingBox, BoundingBoxesOnImage


# 将x1, y1, x2, y2转换成yolo所需要的x, y, w, h格式
def xyxy2xywh(img, box):
    h, w, _ = img.shape
    x = (box[0] + box[2]) / 2.0 / w
    y = (box[1] + box[3]) / 2.0 / h
    w = (box[2] - box[0]) /w
    h = (box[3] - box[1]) /h
    return (x, y, w, h)         

# 将中心坐标（x,y）宽高（w, h）转为左上角坐标和右下角坐标的形式（x1, y1, x2, y2）
def xywh2xyxy_np(img, box):
    y = np.zeros_like(box)
    h, w, _ = img.shape  # 注意: 高，宽，通道数

    y[..., 0] = box[..., 0]*w - 0.5*box[..., 2]*w  # *w 目的: 从归一化的原始文件坐标xywh转到 xyxy
    y[..., 1] = box[..., 1]*h - 0.5*box[..., 3]*h
    y[..., 2] = box[..., 0]*w + 0.5*box[..., 2]*w
    y[..., 3] = box[..., 1]*h + 0.5*box[..., 3]*h

    return y


# 数据增强
def ImgAug(img, boxes):

    size = img.shape   # 注意: 高，宽，通道数

    # 转换 xywh to xyxy
    boxes = np.array(boxes)
    boxes[:, 1:] = xywh2xyxy_np(img, boxes[:, 1:])
    
    # 初始化原始图像周围的边界框
    bounding_boxes = BoundingBoxesOnImage(
        [BoundingBox(*box[1:], label=box[0]) for box in boxes],
        shape=img.shape
    )
    
    seq = iaa.Sequential([  # 定义变换序列, 可根据需要自行增减或修改参数
        # iaa.AddToHue((-20, 20)),           # 色调随机
        iaa.Sharpen((0.0, 0.2)),           # 锐化处理
        # iaa.Affine(rotate=(-35, 35)),  #仿射变换，旋转 
        # iaa.Affine(translate_percent=(-0.2, 0.2)),  # 平移 
        iaa.Affine(scale={"x": (0.5,0.7),"y": (0.5,0.7)}), # 缩放
        # iaa.AddToBrightness((-30, 30)),    # 改变亮度

        # 用高斯模糊，均值模糊，中值模糊中的一种增强。OneOf：选择一个来变换
        # iaa.OneOf([
        #     iaa.GaussianBlur((0, 3.0)),
        #     iaa.AverageBlur(k=(2, 7)),  # 核大小2~7之间，k=((5, 7), (1, 3))时，核高度5~7，宽度1~3
        #     iaa.MedianBlur(k=(3, 11)),
        # ]),

        # 加入高斯噪声
        # iaa.AdditiveGaussianNoise(
        #     loc=0, scale=(0.0, 0.16 * 255), per_channel=0.6
        # ),
        # iaa.Dropout([0.0, 0.01]),          # 随机去掉一些像素点，即把这些像素点变成0

    ], random_order=True)
    
    # 固定变换
    seq_det = seq.to_deterministic()

    # 变换图像和bounding box
    image_aug = seq_det.augment_images([img])[0]
    bbs_aug = seq_det.augment_bounding_boxes([bounding_boxes])[0]
    
    # 输出变换前后boxes 以及 增强后的图片
    # for i in range(len(bounding_boxes)):
    #     before = bounding_boxes[i]
    #     after = bbs_aug.bounding_boxes[i]
    #     print("BB %d: (%.4f, %.4f, %.4f, %.4f) -> (%.4f, %.4f, %.4f, %.4f)" % (i,
    #         before.x1, before.y1, before.x2, before.y2,
    #         after.x1, after.y1, after.x2, after.y2)
    #     )
    # ia.imshow(bbs_aug.draw_on_image(image_aug,size=2))

    # 增强后的boxes(xyxy) 转换回 xywh
    boxes = np.zeros((len(bbs_aug), 5))
    for box_idx, box in enumerate(bbs_aug):
        x1 = box.x1
        y1 = box.y1
        x2 = box.x2
        y2 = box.y2
 
        # (x, y, w, h)
        boxes[box_idx, 0] = box.label
        boxes[box_idx, 1:] = xyxy2xywh(img,(x1, y1, x2, y2))
        # print("(%.4f, %.4f, %.4f, %.4f)" %(boxes[box_idx, 1],boxes[box_idx, 2],boxes[box_idx, 3],boxes[box_idx, 4]))

    return image_aug, boxes

# 目录是否存在
def mkdir(path):
    # 去除首位空格
    path = path.strip()
    # 去除尾部 \ 符号
    path = path.rstrip("\\")
    # 判断路径是否存在
    isExists = os.path.exists(path)
    # 判断结果
    if not isExists:
        # 如果不存在则创建目录
        os.makedirs(path)
        print(path + ' 创建成功')
        return True
    else:
        # 如果目录存在则不创建，并提示目录已存在
        print(path + ' 目录已存在')
        return False

# 读取图片name
def GetImgNameByEveryDir(file_dir, imgProperty):
    FileName = []
    for root, dirs, files in os.walk(file_dir):
        for file in files:
            if os.path.splitext(file)[1] in imgProperty:
                FileName.append(file)  # 保存图片名称
    return FileName

# 获取box信息 label x y w h
def readBoxes(txt_path):
    boxes = []
    with open(txt_path) as file:
        txt_lines = file.readlines()
        for txt_line in txt_lines:
            box = txt_line.rstrip().split(" ")
            boxes.append([int(box[0]), float(box[1]), float(box[2]), float(box[3]), float(box[4])])
 
    return boxes
 

if __name__ == "__main__":

    IMG_DIR = r"datasets\myData\images\train"
    LABEL_DIR = r"datasets\myData\labels\train"

    # 存储增强后的影像文件夹路径
    AUG_IMG_DIR = r"datasets\mydataScale_Down"
    mkdir(AUG_IMG_DIR)
    # # 存储增强后的Label文件夹路径
    # AUG_LABEL_DIR = r"G:\A\example\mydataAu"
    # mkdir(AUG_LABEL_DIR)

    img_list = GetImgNameByEveryDir(IMG_DIR, ['.jpg', '.jpeg'])
    # print(img_list)
    
    for img_name in tqdm(img_list):

        boxes = []
        img_path = IMG_DIR + '\\' + img_name

        img = cv2.imread(img_path)
        if(img_name[-4:] == 'jpeg'):
            txt_path = LABEL_DIR + '\\' + img_name[:-5] + '.txt'
        else:
            txt_path = LABEL_DIR + '\\' + img_name[:-4] + '.txt'
            
        boxes = readBoxes(txt_path)
        boxes = np.array(boxes)

        img_aug, bbs_aug = ImgAug(img, boxes)

        save_name = AUG_IMG_DIR + "/" + img_name[:-4] + "_copy5"
        cv2.imwrite(save_name + '.jpg', img_aug)
        txt_file = open(save_name + '.txt', 'w')
        for line in bbs_aug:
            bb = str(int(line[0])) + ' ' + str(line[1]) + ' ' + str(line[2]) + ' ' + str(line[3]) + ' ' + str(
                line[4]) + '\n'
            txt_file.write(bb)
        txt_file.close()
