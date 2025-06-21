import os
import torch
from scipy.io import loadmat
import scipy.io as sio

def convert_mat_folder_to_pt(input_folder, output_folder):
    """
    将一个文件夹中的所有 .mat 文件转换为 .pt 格式并保存到目标文件夹。

    :param input_folder: str, 输入 .mat 文件所在文件夹路径
    :param output_folder: str, 输出 .pt 文件保存文件夹路径
    """
    # 确保目标文件夹存在
    os.makedirs(output_folder, exist_ok=True)

    # 遍历文件夹中的所有文件
    for filename in os.listdir(input_folder):
        if filename.endswith('.mat'):  # 只处理 .mat 文件
            input_path = os.path.join(input_folder, filename)
            output_path = os.path.join(output_folder, filename.replace('.mat', '.pt'))
            try:
                # 加载 .mat 文件
                mat_data = sio.loadmat(input_path)

                # 提取 Raw 和 RawJ_noise
                raw = mat_data.get('Raw', None)
                rawj_noise = mat_data.get('RawJ_noise', None)

                # 检查是否成功提取
                if raw is None or rawj_noise is None:
                    raise KeyError("Raw 或 RawJ_noise 不存在于 .mat 文件中。")

                # 转换为 PyTorch 张量
                raw_tensor = torch.tensor(raw, dtype=torch.complex64)  # Raw 是复数数据
                rawj_noise_tensor = torch.tensor(rawj_noise, dtype=torch.complex64)  # RawJ_noise 也是复数数据

                # 保存为 .pt 文件
                torch.save({'Raw': raw_tensor, 'RawJ_noise': rawj_noise_tensor}, output_path)
                # print(f"成功保存 Raw 和 RawJ_noise 到 {output_path}")
            except Exception as e:
                print(f"转换失败: {input_path}，错误: {e}")


# 示例调用
input_folder = r"F:\BaiduSyncdisk\chaitu\OtherMethod\Millimeter_RV\demo8_test\11Alltest\test_PSLR\data"  # 替换为包含 .mat 文件的文件夹路径
output_folder = r"F:\BaiduSyncdisk\chaitu\OtherMethod\Millimeter_RV\demo8_test\11Alltest\test_PSLR\test"   # 替换为保存 .pt 文件的文件夹路径
os.makedirs(output_folder, exist_ok=True)
convert_mat_folder_to_pt(input_folder, output_folder)
