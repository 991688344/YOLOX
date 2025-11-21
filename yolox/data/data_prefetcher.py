#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# Copyright (c) Megvii, Inc. and its affiliates.

import torch


class DataPrefetcher:
    """
    DataPrefetcher is inspired by code of following file:
    https://github.com/NVIDIA/apex/blob/master/examples/imagenet/main_amp.py
    It could speedup your pytorch dataloader. For more information, please check
    https://github.com/NVIDIA/apex/issues/304#issuecomment-493562789.
    """

    def __init__(self, loader):
        self.loader = iter(loader) # 将 DataLoader 转为迭代器（可逐个取 batch）
        # 解为 GPU 上的 “任务队列”，多个流可以并行执行任务。PyTorch 默认使用 “默认流”，而 DataPrefetcher 会创建一个 “新的异步流” 专门处理数据传输
        self.stream = torch.cuda.Stream()# # 创建一个新的 CUDA 异步流（专门用于数据传输）
        self.input_cuda = self._input_cuda_for_image #  # 绑定“输入数据转 GPU”的实现（图像专用）
        self.record_stream = DataPrefetcher._record_stream_for_image # 绑定“数据关联流”的实现
        self.preload()

    def preload(self):
        try:
            # 从迭代器取“下一批”数据（input: 图像数据, target: 标签）
            self.next_input, self.next_target, _, _ = next(self.loader)
        except StopIteration:
            # 数据取完了，置空标识
            self.next_input = None
            self.next_target = None
            return

        with torch.cuda.stream(self.stream):
            self.input_cuda() # 调用 _input_cuda_for_image，将 input 移到 GPU
            # 表示 “数据从 CPU 传输到 GPU 时不阻塞 CPU 线程”，允许 CPU 继续执行其他任务（如预处理下一批数据）
            # 将 target 移到 GPU，non_blocking=True 表示异步传输
            self.next_target = self.next_target.cuda(non_blocking=True)

    def next(self):
        # 1. 确保当前流（默认流）等待异步流（数据传输流）完成
        torch.cuda.current_stream().wait_stream(self.stream)
        # 2. 取出预加载好的 data 和 target（已在 GPU 上）
        input = self.next_input
        target = self.next_target
        # 3. 若 input 存在，将其与当前流（默认流）关联（避免数据被其他流篡改）
        if input is not None:
            self.record_stream(input)
        # 4. 若 target 存在，同样关联当前流
        if target is not None:
            target.record_stream(torch.cuda.current_stream())
        # 5. 预加载下一批数据（关键：在返回当前批的同时，触发下一批的传输）
        self.preload()
        # 6. 返回当前批数据（已在 GPU 上，可直接用于计算）
        return input, target

    def _input_cuda_for_image(self):
        self.next_input = self.next_input.cuda(non_blocking=True)

    @staticmethod
    def _record_stream_for_image(input):
        input.record_stream(torch.cuda.current_stream())
