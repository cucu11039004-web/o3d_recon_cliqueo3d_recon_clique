import os
import cv2

# 输入文件夹路径和输出文件夹路径
# input_folder = r'D:\ACode\recon\img\depth'
# output_folder = r'D:\ACode\recon\img\depth2color'

input_folder = r'D:\ACode\recon\ceshi\depth'
output_folder = r'D:\ACode\recon\ceshi\color\depth2color'

# 列出文件夹中所有的深度图像文件名
files = os.listdir(input_folder)
depth_files = [os.path.join(input_folder, f) for f in files if f.endswith('.png')]

# 遍历所有深度图像文件并将其转换为伪彩色图像并保存到输出文件夹中
for depth_file in depth_files:
    # 读取深度图像并将其转换为灰度图像
    depth = cv2.imread(depth_file, cv2.IMREAD_ANYDEPTH)
    gray = cv2.convertScaleAbs(depth, alpha=(0.07))  # default = 255.0 / 65535.0 ,表面来看，alpha值越大，色差越明显，且越暖

    # 将灰度图像转换为伪彩色图像
    color = cv2.applyColorMap(gray, cv2.COLORMAP_JET)

    # 构造输出文件路径
    output_file = os.path.join(output_folder, os.path.basename(depth_file))

    # 保存伪彩色图像到输出文件夹中
    cv2.imwrite(output_file, color)




