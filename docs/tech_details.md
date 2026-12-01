# 技术细节—答辩准备

## 一、JSON转YOLO归一化格式

原始标注(天池JSON格式)：
name: d6718...jpg
defect_name: 结头
bbox: [2000.66, 326.38, 2029.87, 355.59]

bbox为绝对像素坐标[x1,y1,x2,y2]。

转换公式(YOLO格式：class_id cx cy w h)：
  cx = ((x1+x2)/2) / image_width
  cy = ((y1+y2)/2) / image_height
  w = (x2-x1) / image_width
  h = (y2-y1) / image_height

图像尺寸：2446 x 1000

示例：
  cx = ((2000.66+2029.87)/2)/2446 = 0.824
  cy = ((326.38+355.59)/2)/1000 = 0.341
  w = (2029.87-2000.66)/2446 = 0.012
  h = (355.59-326.38)/1000 = 0.029

YOLO标注：28 0.824 0.341 0.012 0.029
(28为结头的类ID)

## 二、残差连接(ResNet)原理

问题背景：CNN层数加深会出现退化问题，深层网络难以优化。

核心思想：不直接学习目标映射H(x)，而是学习残差F(x)=H(x)-x，再通过跳跃连接恢复：output = F(x) + x

基本模块(BasicBlock)结构：
输入x -> Conv3x3+BN+ReLU -> Conv3x3+BN -> 跳跃连接(+) -> ReLU -> 输出

数学模型：output = sigma(F(x,Wi) + Ws*x)
F：卷积层学习的残差映射
Ws：1x1卷积(维度不匹配时使用)
sigma：ReLU激活

优势：
1. 梯度可直接通过跳跃连接回传，解决梯度消失
2. 残差映射比原映射更容易优化(F(x)->0时接近恒等)
3. 允许构建极深网络而不退化

在LocalBranch中的应用：
输入640x640 -> Stem(Conv7x7+BN+ReLU+MaxPool,64ch,160x160)
Layer1(2个BasicBlock,64ch,160x160)
Layer2(2个BasicBlock,128ch,80x80)
Layer3(2个BasicBlock,256ch,40x40)
Layer4(2个BasicBlock,512ch,20x20)
-> Aggregation Head(Conv1x1x3压缩到3通道)
-> 增强图输出(640x640,3通道)

残差连接在每个BasicBlock内部发挥作用，使18层ResNet在织物数据集上也能稳定训练。
