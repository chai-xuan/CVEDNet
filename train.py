

import torch
import yaml
import argparse
import numpy as np
from tqdm import tqdm
from torch.optim import Adam
from dataset.train_dataset import TrainDataset
from models.CVEDNet import CVEDNet
from sub.sub import save_model
import random
from torch.utils.tensorboard import SummaryWriter
from torch.nn.utils import clip_grad_norm_
from torchmetrics.audio import ScaleInvariantSignalNoiseRatio
from sub.pc_loss1 import pulse_compression_loss

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')



def train(args):
    ############### config file ################
    with open(args.config_path, 'r') as file:
        try:
            config = yaml.safe_load(file)
        except yaml.YAMLError as exc:
            print(exc)
    print(config)
    train_config = config['train_params']
    writer = SummaryWriter(log_dir=train_config['task_name'])
    ############### seed ################
    seed = train_config['seed']
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    ############### dataset ################
    meta_path = train_config['dataset']
    train_loader, val_loader = TrainDataset.loaders_trAndtv(meta_path=meta_path,batch_size=train_config['batch_size'], NumWorkers=8) # train_config['autoencoder_batch_size']
    test_loader = TrainDataset.loaders_test(meta_path=meta_path,batch_size=train_config['batch_size'], NumWorkers=8) # train_config['autoencoder_batch_size']

    ############### Instantiate the model ################
    model = CVEDNet().to(device)
    num_epochs = train_config['epochs']
    epochStart = 0
    ############### optimizer and scheduler ################
    optimizer_g = Adam(model.parameters(), lr=train_config['lr'])
    ############### loss ################
    recon_criterion = torch.nn.MSELoss().to(device)
    si_snr = ScaleInvariantSignalNoiseRatio().to(device)
    pc_loss = pulse_compression_loss()
    ############### 训练的Flag初始化 ################
    best_loss = float('inf')
    ############### 预训练数据 ################
    # pt = torch.load(r'H:\OneDrive\chaitu\ML\diffusion\WaveNet\output\exp9\train8_8\last_ep369_loss=10.4168_recon=9.2291_sisdr=-8.265024727963386.pth', map_location=device)
    # model.load_state_dict(pt['model_state_dict'], strict=True)
    # epochStart = pt['epoch'] # 得改
    # num_epochs = num_epochs-epochStart
    # optimizer_g.load_state_dict(pt['optim_state_dict'])
    ############### 开始训练 ################
    for idx in range(num_epochs): # 每个epoch
        epoch_idx = epochStart+idx
        ######### train ##########
        model.train()
        train_losses = []
        tr_recon_losses = []
        tr_sisdr_losses = []
        tr_pc_losses = []
        for im in tqdm(train_loader): # 每个batchsize
            ## train ##
            optimizer_g.zero_grad()
            ######### model output ##########
            input = im[0].to(device)  # 0:MIX 1:source
            GroundTrue = im[1].to(device)  # 0:MIX 1:source
            output = model(input) # 好了，现在改model
            output = output
            ######### calculate loss ##########
            GroundTrue = GroundTrue.real , GroundTrue.imag
            recon_loss = (recon_criterion(output[0], GroundTrue[0])+recon_criterion(output[1], GroundTrue[1]))
            PC_loss = pc_loss(output[0] + 1j * output[1], GroundTrue[0] + +1j * GroundTrue[1])
            sisnr = 0.5*(si_snr(output[0], GroundTrue[0]) + si_snr(output[1], GroundTrue[1]))
            g_loss_actually = recon_loss+PC_loss
            ############# backward #############
            g_loss_actually.backward(retain_graph=True) #
            clip_grad_norm_(model.parameters(), 50) # 梯度裁剪
            optimizer_g.step()
            ############# loss logging #############
            tr_recon_losses.append(recon_loss.item())
            tr_pc_losses.append(PC_loss.item())
            tr_sisdr_losses.append(sisnr.item())

            train_losses.append(g_loss_actually.item())
        ###################### loss epoch ################################
        tr_Loss_epoch = np.mean(train_losses)
        ########################## logging And print ################################
        writer.add_scalar('lr', optimizer_g.param_groups[0]['lr'], epoch_idx)
        writer.add_scalar('tr_Loss_epoch', tr_Loss_epoch, epoch_idx)
        writer.add_scalar('tr_recon_loss', np.mean(tr_recon_losses), epoch_idx)
        writer.add_scalar('tr_pc_loss', np.mean(tr_pc_losses), epoch_idx)
        writer.add_scalar('tr_sisdr', np.mean(tr_sisdr_losses), epoch_idx)
        writer.add_scalar('tr_loss', np.mean(train_losses), epoch_idx)
        print(
            'train: epoch: {} | tr_pc_loss: {:.4f} | Recon Loss : {:.4f} | sisdr : {:.4f} | gLoss {:.4f} '.
            format(epoch_idx + 1,
                   np.mean(tr_pc_losses) ,
                   np.mean(tr_recon_losses),
                   np.mean(tr_sisdr_losses),
                   tr_Loss_epoch))

        ######### val ##########
        if epoch_idx%10 == 0 :
            model.eval()
            val_losses = []
            val_recon_losses = []
            val_sisdr_losses = []
            val_pc_losses = []
            with torch.no_grad():
                for im in tqdm(val_loader):  # 每个batchsize
                    optimizer_g.zero_grad()
                    ######### model output ##########
                    input = im[0].to(device)  # 0:MIX 1:source
                    GroundTrue = im[1].to(device)  # 0:MIX 1:source
                    output = model(input)

                    ######### calculate loss ##########
                    GroundTrue = GroundTrue.real, GroundTrue.imag
                    recon_loss = (recon_criterion(output[0], GroundTrue[0]) + recon_criterion(output[1], GroundTrue[1]))
                    PC_loss = pc_loss(output[0] + 1j * output[1], GroundTrue[0] + +1j * GroundTrue[1])
                    sisnr = 0.5 * (si_snr(output[0], GroundTrue[0]) + si_snr(output[1], GroundTrue[1]))

                    g_loss = recon_loss + PC_loss  # recon_loss + recon_loss + STFT_loss + PC_loss

                    ############# loss step logging #############
                    val_recon_losses.append(recon_loss.item())
                    val_sisdr_losses.append(sisnr.item())
                    val_losses.append(g_loss.item())
                    val_pc_losses.append(PC_loss.item())
            ###################### loss epoch ################################
            val_Loss_epoch = np.mean(val_losses)

            ########################## save model ################################
            save_val_Loss_epoch = -np.mean(val_sisdr_losses)
            save_folder = train_config['task_name']
            model_filename = f"ep{epoch_idx}_loss={val_Loss_epoch:.4f}_recon={np.mean(val_recon_losses):.4f}_sisdr={np.mean(val_sisdr_losses)}.pth"
            best_loss = save_model(epoch_idx,optimizer_g.state_dict(),model.state_dict(), save_val_Loss_epoch, best_loss,save_folder, model_filename)

            ########################## logging And print ################################
            writer.add_scalar('val_Loss_epoch', val_Loss_epoch, epoch_idx)
            writer.add_scalar('val_recon_loss', np.mean(val_recon_losses), epoch_idx)
            writer.add_scalar('val_pc_loss', np.mean(val_pc_losses), epoch_idx)
            writer.add_scalar('val_sisdr', np.mean(val_sisdr_losses), epoch_idx)
            print(
                'val: epoch: {} | val_pc_loss: {:.4f}  | Recon Loss : {:.4f} | sisdr : {:.4f} | gLoss {:.4f}'.
                format(epoch_idx + 1,
                       np.mean(val_pc_losses),
                       np.mean(val_recon_losses),
                       np.mean(val_sisdr_losses),
                       val_Loss_epoch))

            ######### test ##########
        if epoch_idx % 10 == 0:
            model.eval()
            test_losses = []
            test_recon_losses = []
            test_sisdr_losses = []
            test_pc_losses = []
            with torch.no_grad():
                for im in tqdm(test_loader):
                    optimizer_g.zero_grad()
                    ######### model output ##########
                    input = im[0].to(device)  # 0:MIX 1:source
                    GroundTrue = im[1].to(device)
                    output = model(input)

                    ######### calculate loss ##########
                    GroundTrue = GroundTrue.real, GroundTrue.imag
                    recon_loss = (recon_criterion(output[0], GroundTrue[0]) + recon_criterion(output[1], GroundTrue[1]))
                    PC_loss = pc_loss(output[0] + 1j * output[1], GroundTrue[0] + +1j * GroundTrue[1])
                    sisnr = 0.5 * (si_snr(output[0], GroundTrue[0]) + si_snr(output[1], GroundTrue[1]))
                    # total
                    g_loss = recon_loss + PC_loss  # recon_loss + recon_loss + STFT_loss + PC_loss

                    ############# loss step logging #############
                    test_recon_losses.append(recon_loss.item())
                    test_sisdr_losses.append(sisnr.item())
                    test_losses.append(g_loss.item())
                    test_pc_losses.append(PC_loss.item())
            ###################### loss epoch ################################
            test_Loss_epoch = np.mean(test_losses)


            ########################## logging And print ################################
            writer.add_scalar('test_Loss_epoch', test_Loss_epoch, epoch_idx)
            writer.add_scalar('test_recon_loss', np.mean(test_recon_losses), epoch_idx)
            writer.add_scalar('test_pc_loss', np.mean(test_pc_losses), epoch_idx)
            writer.add_scalar('test_sisdr', np.mean(test_sisdr_losses), epoch_idx)
            print(
                'test: epoch: {} | test_pc_loss: {:.4f}  | Recon Loss : {:.4f} | sisdr : {:.4f} | gLoss {:.4f}'.
                format(epoch_idx + 1,
                       np.mean(test_pc_losses),
                       np.mean(test_recon_losses),
                       np.mean(test_sisdr_losses),
                       test_Loss_epoch))



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Arguments for ddpm training')
    parser.add_argument('--config', dest='config_path',
                        default='config/setting.yaml', type=str)
    args = parser.parse_args()
    train(args)
