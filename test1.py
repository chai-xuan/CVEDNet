
# 单脉冲信号

import torch
import yaml
import argparse
import os
import numpy as np
from tqdm import tqdm
from dataset.Jam4_dataset6 import Jam4Dataset
from models.CVEDNet import CVEDNet
from torchmetrics.audio import ScaleInvariantSignalNoiseRatio,ScaleInvariantSignalDistortionRatio,ComplexScaleInvariantSignalNoiseRatio
import torch.nn as nn
import random
from scipy.io import savemat

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def test(args):
    ############### config file ################
    with open(args.config_path, 'r') as file:
        try:
            config = yaml.safe_load(file)
        except yaml.YAMLError as exc:
            print(exc)
    print(config)
    test_config = config['test_params']
    train_config = config['train_params']
    ################## seed ################
    seed = train_config['seed']
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    ################ dataset ################
    test_loader = Jam4Dataset.loaders_test(meta_path=test_config['dataset'],batch_size=test_config['batch_size'])

    ############### Instantiate the model ################
    model = CVEDNet().to(device)
    #################### loss #####################
    recon_criterion = torch.nn.MSELoss().to(device)
    MSE_zhibiao = nn.MSELoss(reduction="mean").to(device)
    si_snr = ScaleInvariantSignalNoiseRatio().to(device)
    si_sdr = ScaleInvariantSignalDistortionRatio().to(device)
    c_si_snr = ComplexScaleInvariantSignalNoiseRatio().to(device)
    ############### 预训练数据 ################
    pt = torch.load(test_config['model_path'],map_location=device)
    model.load_state_dict(pt['model_state_dict'], strict=True)
    ############### test begin ################
    model.eval()
    output_dir = test_config['output_dir']
    outputList = []
    current_FileName = ''
    with torch.no_grad():
        epoch_idx = 0
        ######### train ##########
        train_losses = []
        tr_recon_losses = []
        tr_sisnr_losses = []
        tr_sisdr_losses = []
        tr_c_sisnr_losses = []
        tr_sisnr_losses1 = []
        tr_sisdr_losses1 = []
        tr_c_sisnr_losses1 = []
        tr_rmse_loss = []
        for i, im in enumerate(tqdm(test_loader)):
            ######### model output ##########
            input = im[0].to(device)  # 0:MIX 1:source
            GroundTrue = im[1].to(device)
            output = model(input)
            FileName = im[2]
            ######### calculate loss ##########
            # L2 Loss
            GroundTrue1 = GroundTrue.real , GroundTrue.imag
            input1 = input.real , input.imag
            ## 计算输出的损失
            recon_loss = 0.5*(recon_criterion(output[0], GroundTrue1[0])+recon_criterion(output[1], GroundTrue1[1]))
            # sisnr_loss
            sisnr1 = 0.5*(si_snr(output[0], GroundTrue1[0])+si_snr(output[1], GroundTrue1[1]))
            # sisdr_loss
            sisdr1 = 0.5 * (si_sdr(output[0], GroundTrue1[0]) + si_sdr(output[1], GroundTrue1[1]))
            # c_sisnr
            c_sisnr1 = c_si_snr(output[0] + 1j * output[1], GroundTrue1[0] + 1j * GroundTrue1[1])
            ## 计算原始的损失
            # sisnr_loss
            sisnr2 = 0.5*(si_snr(input1[0], GroundTrue1[0])+si_snr(input1[1], GroundTrue1[1]))
            # sisdr_loss
            sisdr2 = 0.5 * (si_sdr(input1[0], GroundTrue1[0]) + si_sdr(input1[1], GroundTrue1[1]))
            # c_sisnr
            c_sisnr2 = c_si_snr(input1[0]+1j*input1[1] ,GroundTrue1[0]+1j*GroundTrue1[1] )

            sisnr = sisnr1 - sisnr2
            sisdr = sisdr1 - sisdr2
            c_sisnr = c_sisnr1 - c_sisnr2

            # RMSEzhibiao
            RMSEzhibiao = 0.5*(torch.sqrt(MSE_zhibiao(output[0], GroundTrue1[0]))+torch.sqrt(MSE_zhibiao(output[1], GroundTrue1[1])))


            ############# save #############
            output_complex = torch.complex(output[0], output[1])
            outputs = output[0]+1j*output[1]

            for i in range(len(FileName)):
                file_name = os.path.join(output_dir, f'{FileName[i]}.mat')
                result = {
                    'output': np.array(outputs[i,:,:].cpu())
                }
                savemat(file_name, result)
                outputList.clear()
                current_FileName = FileName
            for i in range(input.size(0)):  # 循环每个样本
                outputList.append(output_complex[i, :, :].squeeze().cpu().numpy())

            ############# loss logging #############
            tr_recon_losses.append(recon_loss.item())
            tr_sisnr_losses.append(sisnr.item())
            tr_sisdr_losses.append(sisdr.item())
            tr_c_sisnr_losses.append(c_sisnr.item())
            tr_sisnr_losses1.append(sisnr1.item())
            tr_sisdr_losses1.append(sisdr1.item())
            tr_c_sisnr_losses1.append(c_sisnr1.item())
            tr_rmse_loss.append(RMSEzhibiao.item())
        ####### 最后一个样本的处理 ###########
        file_name = os.path.join(output_dir, f'{current_FileName[i]}.mat')
        result = {
            # 'input': np.array(inputList),  # 转换为 numpy 数组以便保存
            #              'GroundTrue': np.array(GroundTrueList),
            'output': np.array(outputList)
        }
        savemat(file_name, result)


        ###################### loss epoch ################################
        tr_Loss_epoch = np.mean(train_losses)
        ########################## print ################################
        print(
            'train: epoch: {} | Recon Loss : {:.4f} | sisnr1 : {:.4f}  | sisdr1 : {:.4f}  | c_sisnr1 : {:.4f} | Rmse : {:.4f} ' .
            format(epoch_idx + 1,
                   np.mean(tr_recon_losses),
                   np.mean(tr_sisnr_losses1),np.mean(tr_sisdr_losses1),np.mean(tr_c_sisnr_losses1),np.mean(tr_rmse_loss),
                   tr_Loss_epoch))
        print(
            'train: epoch: {} | Recon Loss : {:.4f} | sisnr : {:.4f}  | sisdr : {:.4f}  | c_sisnr : {:.4f} | Rmse : {:.4f} '.
            format(epoch_idx + 1,
                   np.mean(tr_recon_losses),
                   np.mean(tr_sisnr_losses),np.mean(tr_sisdr_losses),np.mean(tr_c_sisnr_losses),np.mean(tr_rmse_loss),
                   tr_Loss_epoch))



if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='Arguments for ddpm training')
    parser.add_argument('--config', dest='config_path',
                        default='config/setting.yaml', type=str)
    args = parser.parse_args()
    test(args)
