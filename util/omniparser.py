from util.utils import get_som_labeled_img, get_caption_model_processor, get_yolo_model, check_ocr_box
import torch
from PIL import Image
import io
import base64 # 编解码标准库模块
from typing import Dict
class Omniparser(object):# object祖宗类
    
    def __init__(self, config: Dict):
        self.config = config
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

        self.som_model = get_yolo_model(model_path=config['som_model_path'])
        self.caption_model_processor = get_caption_model_processor(model_name=config['caption_model_name'], model_name_or_path=config['caption_model_path'], device=device)
        print('Omniparser initialized!!!')

    def parse(self, image_base64: str):# 定义实例方法，接受一个image—base64字符串
        
        image_bytes = base64.b64decode(image_base64)# 解码base64字符串，得到图像的字节流
        image = Image.open(io.BytesIO(image_bytes))# 将字节流转换为PIL图像对象
        print('image size:', image.size)
        
        box_overlay_ratio = max(image.size) / 3200 # 计算图像尺寸与基准尺寸的比例
        draw_bbox_config = {
            'text_scale': 0.8 * box_overlay_ratio,# 文字缩放比例
            'text_thickness': max(int(2 * box_overlay_ratio), 1),# 文字粗细
            'text_padding': max(int(3 * box_overlay_ratio), 1),# 文字内边距
            'thickness': max(int(3 * box_overlay_ratio), 1),#  边框粗细
        }

        (text, ocr_bbox), _ = check_ocr_box(image, display_img=False, output_bb_format='xyxy', easyocr_args={'text_threshold': 0.8}, use_paddleocr=False)# 检测图像中的文本和对应的边界框
        dino_labled_img, label_coordinates, parsed_content_list = get_som_labeled_img(
            image, 
            self.som_model, # 调用目标检测模型
            BOX_TRESHOLD = self.config['BOX_TRESHOLD'], # 目标检测阈值，置信度过低的目标会被忽略
            output_coord_in_ratio=True, # 以比例形式输出坐标，归一化
            ocr_bbox=ocr_bbox,draw_bbox_config=draw_bbox_config, # 传入OCR检测到的边界框和绘制配置
            caption_model_processor=self.caption_model_processor, 
            ocr_text=text,use_local_semantics=True, # 局部语义融合，对box做caption和embedding
            iou_threshold=0.7, #较大（0.6~0.8）→ 宽松抑制，允许更多重叠框同时存在。
            scale_img=False, #不进行resize，保持原图尺寸
            batch_size=128)
        #   对图像进行目标检测和文本识别，返回带有标签的图像、标签坐标和解析内容列表
        
        return dino_labled_img, parsed_content_list