#!/usr/bin/env python3
# Copyright (c) Megvii, Inc. and its affiliates.

import argparse
import os
import glob  # 用于遍历文件夹MP4文件
from tqdm import tqdm  # 进度条显示

import cv2
import numpy as np
import onnxruntime

import sys
# 获取当前文件所在目录的绝对路径
current_dir = os.path.dirname(os.path.abspath(__file__))

# 将当前目录添加到系统路径
sys.path.append(current_dir)
print("current_dir:", current_dir)
# 获取祖父目录
grandparent_dir = os.path.dirname(os.path.dirname(current_dir))
print("grandparent_dir:", grandparent_dir)
sys.path.append(grandparent_dir)

from yolox.data.data_augment import preproc as preprocess
from yolox.utils import mkdir, multiclass_nms, demo_postprocess, decoupled_demo_postprocess


def vis(img, boxes, scores, cls_ids, conf=0.5, class_names=None):
    """绘制预测结果（原函数不变）"""
    for i in range(len(boxes)):
        box = boxes[i]
        cls_id = int(cls_ids[i])
        score = scores[i]
        if score < conf:
            continue
        x0 = int(box[0])
        y0 = int(box[1])
        x1 = int(box[2])
        y1 = int(box[3])

        color = (_COLORS[cls_id] * 255).astype(np.uint8).tolist()
        text = '{}:{:.1f}%'.format(class_names[cls_id], score * 100)
        txt_color = (0, 0, 0) if np.mean(_COLORS[cls_id]) > 0.5 else (255, 255, 255)
        font = cv2.FONT_HERSHEY_SIMPLEX

        txt_size = cv2.getTextSize(text, font, 0.4, 1)[0]
        cv2.rectangle(img, (x0, y0), (x1, y1), color, 2)

        txt_bk_color = (_COLORS[cls_id] * 255 * 0.7).astype(np.uint8).tolist()
        cv2.rectangle(
            img,
            (x0, y0 + 1),
            (x0 + txt_size[0] + 1, y0 + int(1.5*txt_size[1])),
            txt_bk_color,
            -1
        )
        cv2.putText(img, text, (x0, y0 + txt_size[1]), font, 0.4, txt_color, thickness=1)

    return img


# 颜色配置（原变量不变）
_COLORS = np.array(
    [
        0.000, 0.447, 0.741,
        0.850, 0.325, 0.098,
        0.929, 0.694, 0.125,
        0.494, 0.184, 0.556,
        0.466, 0.674, 0.188,
        0.301, 0.745, 0.933,
        0.635, 0.078, 0.184,
        0.300, 0.300, 0.300,
        0.600, 0.600, 0.600,
        1.000, 0.000, 0.000,
        1.000, 0.500, 0.000,
        0.749, 0.749, 0.000,
        0.000, 1.000, 0.000,
        0.000, 0.000, 1.000,
        0.667, 0.000, 1.000,
        0.333, 0.333, 0.000,
        0.333, 0.667, 0.000,
        0.333, 1.000, 0.000,
        0.667, 0.333, 0.000,
        0.667, 0.667, 0.000,
        0.667, 1.000, 0.000,
        1.000, 0.333, 0.000,
        1.000, 0.667, 0.000,
        1.000, 1.000, 0.000,
        0.000, 0.333, 0.500,
        0.000, 0.667, 0.500,
        0.000, 1.000, 0.500,
        0.333, 0.000, 0.500,
        0.333, 0.333, 0.500,
        0.333, 0.667, 0.500,
        0.333, 1.000, 0.500,
        0.667, 0.000, 0.500,
        0.667, 0.333, 0.500,
        0.667, 0.667, 0.500,
        0.667, 1.000, 0.500,
        1.000, 0.000, 0.500,
        1.000, 0.333, 0.500,
        1.000, 0.667, 0.500,
        1.000, 1.000, 0.500,
        0.000, 0.333, 1.000,
        0.000, 0.667, 1.000,
        0.000, 1.000, 1.000,
        0.333, 0.000, 1.000,
        0.333, 0.333, 1.000,
        0.333, 0.667, 1.000,
        0.333, 1.000, 1.000,
        0.667, 0.000, 1.000,
        0.667, 0.333, 1.000,
        0.667, 0.667, 1.000,
        0.667, 1.000, 1.000,
        1.000, 0.000, 1.000,
        1.000, 0.333, 1.000,
        1.000, 0.667, 1.000,
        0.333, 0.000, 0.000,
        0.500, 0.000, 0.000,
        0.667, 0.000, 0.000,
        0.833, 0.000, 0.000,
        1.000, 0.000, 0.000,
        0.000, 0.167, 0.000,
        0.000, 0.333, 0.000,
        0.000, 0.500, 0.000,
        0.000, 0.667, 0.000,
        0.000, 0.833, 0.000,
        0.000, 1.000, 0.000,
        0.000, 0.000, 0.167,
        0.000, 0.000, 0.333,
        0.000, 0.000, 0.500,
        0.000, 0.000, 0.667,
        0.000, 0.000, 0.833,
        0.000, 0.000, 1.000,
        0.000, 0.000, 0.000,
        0.143, 0.143, 0.143,
        0.286, 0.286, 0.286,
        0.429, 0.429, 0.429,
        0.571, 0.571, 0.571,
        0.714, 0.714, 0.714,
        0.857, 0.857, 0.857,
        0.000, 0.447, 0.741,
        0.314, 0.717, 0.741,
        0.50, 0.5, 0
    ]
).astype(np.float32).reshape(-1, 3)


# 类别定义（原定义不变）
DMS_CLASSES = (
    "Face",
    "Cigarette",
    "Seatbelt",
    "Phone",
)


def process_single_video(video_in_path, video_out_path, session, input_shape, score_thr):
    """处理单个MP4视频的完整流程"""
    print(f"\n=== 开始处理视频: {os.path.basename(video_in_path)} ===")
    
    # 1. 打开输入视频
    cap = cv2.VideoCapture(video_in_path)
    if not cap.isOpened():
        print(f"❌ 无法打开视频: {video_in_path}，跳过该文件")
        return False
    
    # 2. 获取视频基本参数
    fps = cap.get(cv2.CAP_PROP_FPS)  # 帧率
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))  # 帧宽度
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))  # 帧高度
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # 总帧数
    print(f"视频参数: 帧率={fps:.1f}, 尺寸={frame_width}x{frame_height}, 总帧数={total_frames}")
    
    # 3. 配置输出视频（MP4格式，确保兼容性）
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(video_out_path, fourcc, fps, (frame_width, frame_height))
    if not out.isOpened():
        print(f"❌ 无法创建输出视频: {video_out_path}，跳过该文件")
        cap.release()
        return False
    
    # 4. 逐帧处理视频
    pbar = tqdm(total=total_frames, desc="处理进度", unit="frame")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break  # 读取完毕
        
        # 5. 视频帧预处理（与图片推理一致）
        img, ratio,dx, dy = preprocess(frame, input_shape)
        
        # 6. ONNX模型推理
        ort_inputs = {session.get_inputs()[0].name: img[None, :, :, :]}  # 添加batch维度
        output = session.run(None, ort_inputs)
        
        # 7. 后处理（与图片推理一致）
        #predictions = demo_postprocess(output[0], input_shape)[0]
        predictions = decoupled_demo_postprocess(output, input_shape)[0]
        boxes = predictions[:, :4]
        ## 加上letterbox的偏移量dx, dy
        boxes[:, 0] -= dx  # cx
        boxes[:, 1] -= dy  # cy
    
        scores = predictions[:, 4:5] * predictions[:, 5:]
        
        # 8. 边界框格式转换（中心坐标→对角坐标）
        boxes_xyxy = np.ones_like(boxes)
        boxes_xyxy[:, 0] = boxes[:, 0] - boxes[:, 2]/2.
        boxes_xyxy[:, 1] = boxes[:, 1] - boxes[:, 3]/2.
        boxes_xyxy[:, 2] = boxes[:, 0] + boxes[:, 2]/2.
        boxes_xyxy[:, 3] = boxes[:, 1] + boxes[:, 3]/2.
        boxes_xyxy /= ratio  # 缩放回原始帧尺寸
        
        # 9. NMS过滤
        dets = multiclass_nms(boxes_xyxy, scores, nms_thr=0.45, score_thr=0.1)
        
        # 10. 绘制预测结果
        if dets is not None:
            final_boxes, final_scores, final_cls_inds = dets[:, :4], dets[:, 4], dets[:, 5]
            frame = vis(frame, final_boxes, final_scores, final_cls_inds, conf=score_thr, class_names=DMS_CLASSES)
        
        # 11. 写入输出视频
        out.write(frame)
        pbar.update(1)
    
    # 12. 释放资源
    pbar.close()
    cap.release()
    out.release()
    print(f"✅ 视频处理完成！输出路径: {video_out_path}")
    return True


def batch_process_videos(video_input_dir, video_output_dir, model_path, input_shape, score_thr):
    """批量处理文件夹下所有MP4视频"""
    print("=== 开始批量视频推理 ===")
    
    # 1. 校验输入文件夹
    if not os.path.isdir(video_input_dir):
        print(f"❌ 输入路径不是文件夹: {video_input_dir}")
        return
    
    # 2. 创建输出文件夹（自动创建不存在的目录）
    mkdir(video_output_dir)
    print(f"输出文件夹: {video_output_dir}")
    
    # 3. 遍历输入文件夹下所有MP4文件（不区分大小写）
    video_files = glob.glob(os.path.join(video_input_dir, "*.mp4"), recursive=False) + \
                  glob.glob(os.path.join(video_input_dir, "*.MP4"), recursive=False)
    video_files = sorted(video_files)  # 按文件名排序
    
    if not video_files:
        print(f"❌ 输入文件夹 {video_input_dir} 中未找到MP4文件")
        return
    print(f"找到 {len(video_files)} 个MP4文件待处理")
    
    # 4. 加载ONNX模型（只加载一次，复用会话提升效率）
    print(f"\n加载ONNX模型: {model_path}")
    session = onnxruntime.InferenceSession(model_path)
    print("模型加载成功！")
    
    # 5. 依次处理每个视频
    success_count = 0
    for idx, video_in in enumerate(video_files, 1):
        # 生成输出视频路径（保持原文件名）
        video_name = os.path.basename(video_in)
        video_out = os.path.join(video_output_dir, video_name)
        
        # 处理单个视频
        print(f"\n【{idx}/{len(video_files)}】")
        if process_single_video(video_in, video_out, session, input_shape, score_thr):
            success_count += 1
    
    # 6. 批量处理总结
    print(f"\n=== 批量处理完成 ===")
    print(f"总文件数: {len(video_files)}, 成功: {success_count}, 失败: {len(video_files)-success_count}")


def make_parser():
    """解析命令行参数（新增视频输入输出参数）"""
    parser = argparse.ArgumentParser("YOLOX-ONNX视频推理")
    # 模型相关参数
    parser.add_argument(
        "-m", "--model",
        type=str,
        default="yolox.onnx",
        help="YOLOX ONNX模型路径"
    )
    parser.add_argument(
        "-s", "--score_thr",
        type=float,
        default=0.3,
        help="置信度阈值（过滤低置信度预测）"
    )
    parser.add_argument(
        "--input_shape",
        type=str,
        default="640,640",
        help="模型输入尺寸（宽,高），如640,640"
    )
    # 新增：视频输入输出参数
    parser.add_argument(
        "--video-input",
        type=str,
        required=True,
        help="视频输入文件夹路径（包含MP4文件）"
    )
    parser.add_argument(
        "--video-output",
        type=str,
        required=True,
        help="视频输出文件夹路径（自动创建）"
    )
    return parser


if __name__ == '__main__':
    # 1. 解析命令行参数
    args = make_parser().parse_args()
    input_shape = tuple(map(int, args.input_shape.split(',')))  # 转换为(宽,高)元组
    
    # 2. 执行批量视频推理
    batch_process_videos(
        video_input_dir=args.video_input,
        video_output_dir=args.video_output,
        model_path=args.model,
        input_shape=input_shape,
        score_thr=args.score_thr
    )