import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import chirp, fftconvolve
import scipy
import torch.nn.functional as F


# class fft_loss(torch.nn.Module):
#     def __init__(self):
#         """Initialize STFT loss module."""
#         super(fft_loss, self).__init__()
#         # 参考信号
#         Bc = 30e6
#         fs = 2*Bc
#         self.ref = 5000  # 引用距离（单位视情况而定）
#         c = 3e8  # 光速（单位：米/秒）
#         fc = 16e9  # 中心频率（单位：Hz）
#         Tc = 6.4e-6
#         gama = Bc//Tc  # 线性调频斜率（单位：Hz/s）
#         Nr = int(2*fs * Tc)
#         Tr = Nr / fs
#         tr =  2 * self.ref / c +np.linspace(-Tr / 2, +Tr / 2, Nr)  # 时间序列，请根据实际需求设置
#         t_ref = (2 * self.ref) / c
#         # self.Sref = np.exp(1j * 2 * np.pi * fc * (-t_ref)) * np.exp(1j * np.pi * gama * (tr - t_ref) ** 2)
#         self.Sref = np.exp(1j * 2 * np.pi * fc * (-t_ref)) * np.exp(1j * np.pi * gama * (tr - t_ref) ** 2)
#         range_reso = (c / (2 * gama)) * (1 / (2 * Tc))
#         self.range_axis = (np.arange(-Nr//2,Nr//2-1)) * range_reso
#         self.chai = 1
#
#     def forward(self, output_signal,gt_signal):
#         tx_signal = np.load('../datasets/10All_noise/test/ISPRJ18299.npy', allow_pickle=True)
#         tx_signal= tx_signal.item()
#         input_sig = tx_signal['Raw'] # RawJ_noise
#         # input_sig = np.fft.fft(input_sig)
#         pc_f = np.conj(input_sig)*self.Sref
#         pc_t = abs(np.fft.fftshift(np.fft.fft(pc_f))).flatten()
#         # pc_t = pc_t[::-1]
#         # 计算距离点
#         # target_value = (np.float64(tx_signal['r']) - np.float64(self.ref))
#         # TargetDot = np.where(self.range_axis== target_value)[0]
#         # 绘图
#         plt.figure(figsize=(12, 8))
#
#         # 原始 LFM 信号
#         # plt.subplot(3, 1, 1)
#         plt.plot(pc_t.flatten(), label="Transmit Signal (LFM)")
#         plt.title("Transmit Signal (LFM)")
#         plt.xlabel("Time (s)")
#         plt.ylabel("Amplitude")
#         plt.grid()
#         plt.legend()
#         plt.savefig('output_fft1.png')
#         print('122')
#         print('123')

class pulse_compression_loss(torch.nn.Module):
    def __init__(self):
        """Initialize STFT loss module."""
        super(pulse_compression_loss, self).__init__()
        self.l1_factor = 0.1
        self.l2_factor = 1# 0.1 # .1
        # 参考信号
        Bc = 30e6
        fs = 2*Bc
        self.ref = 5000  # 引用距离（单位视情况而定）
        c = 3e8  # 光速（单位：米/秒）
        fc = 16e9  # 中心频率（单位：Hz）
        Tc = 6.4e-6
        gama = Bc//Tc  # 线性调频斜率（单位：Hz/s）
        Nr = int(2*fs * Tc)
        Tr = Nr / fs
        tr =  2 * self.ref / c +torch.linspace(-Tr / 2, +Tr / 2, Nr, device="cuda")  # 时间序列，请根据实际需求设置
        t_ref = torch.tensor(2 * self.ref / c, device="cuda")
        # self.Sref = np.exp(1j * 2 * np.pi * fc * (-t_ref)) * np.exp(1j * np.pi * gama * (tr - t_ref) ** 2)
        Sref = torch.exp(1j * 2 * torch.pi * fc * (-t_ref)) * torch.exp(1j * torch.pi * gama * (tr - t_ref) ** 2)
        self.Sref = torch.fft.fft(torch.fft.fftshift(torch.conj(torch.flip(Sref, dims=(-1,)))))
        range_reso = (c / (2 * gama)) * (1 / (2 * Tc))
        self.range_axis = (torch.arange(-Nr//2,Nr//2-1)) * range_reso
        self.chai = 1

    def forward(self, output_signal,gt_signal):

        if output_signal.dim() == 3:
            output_signal = output_signal.squeeze(1)
        if gt_signal.dim() == 3:
            gt_signal = gt_signal.squeeze(1)
        input_sig = output_signal # RawJ_noise
        input_sig = torch.fft.fft(torch.fft.fftshift(input_sig))
        x_pc_f = input_sig*self.Sref
        x_pc_t = abs(torch.fft.fftshift(torch.fft.ifft(x_pc_f))).flatten()
        # pc_t = pc_t[::-1]
        # # 计算距离点
        # target_value = (np.float64(tx_signal['r']) - np.float64(self.ref))
        # TargetDot = np.where(self.range_axis== target_value)[0]
        y_sig = gt_signal  # RawJ_noise
        y_sig = torch.fft.fft(torch.fft.fftshift(y_sig))
        y_pc_f = y_sig * self.Sref
        y_pc_t = abs(torch.fft.fftshift(torch.fft.ifft(y_pc_f))).flatten()

        x_pc_t_norm = torch.clip(x_pc_t / torch.max(x_pc_t) , 1e-8, None)
        x_pc_t_db =  20 * torch.log10(x_pc_t_norm)
        y_pc_t_norm = torch.clip(y_pc_t / torch.max(y_pc_t) , 1e-8, None)
        y_pc_t_db = 20 * torch.log10(y_pc_t_norm)

        l1_loss = F.l1_loss(y_pc_t_db, x_pc_t_db)
        # l1_loss = torch.norm(y_pc_t_db - x_pc_t_db, p=1)/ #  / torch.norm(y_pc_t_db, p=1)
        l2_loss = torch.norm(y_pc_t - x_pc_t, p="fro") / torch.norm(y_pc_t, p="fro")
        return l2_loss * self.l2_factor + l1_loss * self.l1_factor




        # # 绘图
        # plt.figure(figsize=(12, 8))
        #
        # # 原始 LFM 信号
        # plt.subplot(2, 1, 1)
        # plt.plot(x_pc_t.flatten(), label="Transmit Signal (LFM)")
        # plt.title("Transmit Signal (LFM)")
        # plt.xlabel("Time (s)")
        # plt.ylabel("Amplitude")
        # plt.grid()
        # plt.legend()
        # plt.subplot(2, 1, 2)
        # plt.plot(y_pc_t.flatten(), label="Transmit Signal (LFM)")
        # plt.title("Transmit Signal (LFM)")
        # plt.xlabel("Time (s)")
        # plt.ylabel("Amplitude")
        # plt.grid()
        # plt.legend()
        # plt.savefig('output_fftshift1.png')
        # print('122')
        # print('123')

    # # 接收到的信号
    # plt.subplot(3, 1, 2)
    # plt.plot(t_rx, rx_signal, label="Received Signal")
    # plt.title("Received Signal with Noise and Delay")
    # plt.xlabel("Time (s)")
    # plt.ylabel("Amplitude")
    # plt.grid()
    # plt.legend()
    #
    # # 脉冲压缩结果
    # plt.subplot(3, 1, 3)
    # plt.plot(t_compressed, np.abs(compressed_signal), label="Compressed Signal")
    # plt.title("Pulse Compression Result")
    # plt.xlabel("Time (s)")
    # plt.ylabel("Amplitude")
    # plt.grid()
    # plt.legend()
    #
    # plt.tight_layout()
    # plt.show()


def test_multiresolution_stft_loss():
    """
    Test function for MultiResolutionSTFTLoss.
    Generates random input tensors and computes the loss.
    """
    # Initialize loss module with example parameters
    loss_module = pulse_compression_loss()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # Generate random input and target signals
    # batch_size = 4
    # time_steps = 1024
    # real_part = torch.rand(batch_size, time_steps)  # 实部
    # imag_part = torch.rand(batch_size, time_steps)  # 虚部
    # x = torch.complex(real_part, imag_part)  # 预测信号 (B, T)
    # y = torch.complex(torch.rand_like(real_part), torch.rand_like(imag_part))
    input = np.load('../datasets/10All_noise/test/ISPRJ18299.npy', allow_pickle=True)
    input = input.item()
    x = input['RawJ_noise']
    y = input['Raw']
    y = torch.tensor(y).to(device) if isinstance(y, np.ndarray) else y
    x = torch.tensor(x).to(device) if isinstance(x, np.ndarray) else x

    batchsize = 8
    y = y.repeat(batchsize, 1)
    x = x.repeat(batchsize, 1)

    # Compute the loss
    mag_loss = loss_module(x, y)

    # Print the losses
    print(f"Log STFT Magnitude Loss: {mag_loss.item():.6f}")

# Run the test function
if __name__ == "__main__":
    test_multiresolution_stft_loss()
