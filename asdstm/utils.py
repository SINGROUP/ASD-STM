import os

import numpy as np
import matplotlib.pyplot as plt
import torch

class Logger:
    def __init__(self, path, log_file='loss_log.csv', plot_file='loss_history.png'):
        self.path = path
        self.log_file = log_file
        self.plot_file = plot_file
       
        self.train_losses = []
        self.val_losses = []

        self.log_path = os.path.join(self.path, self.log_file)
        self.plot_path = os.path.join(self.path, self.plot_file)
        self.checkpoints = os.path.join(self.path, 'checkpoints')

        self._init_logger()

    def _init_logger(self):

        if not os.path.exists(self.path):
            os.mkdir(self.path)
            os.mkdir(self.checkpoints)
            with open(self.log_path, 'w') as f:
                f.write('train_loss, val_loss'+'\n')
            self.train_losses = np.array([])
            self.val_losses = np.array([])
        else:
            losses = np.loadtxt(self.log_path, skiprows=1, delimiter=',')
            self.train_losses = losses[:, 0]
            self.val_losses = losses[:, 1]
            
    def log_epoch(self, train_loss, val_loss):
        self.train_losses = np.append(self.train_losses, train_loss)
        self.val_losses = np.append(self.val_losses, val_loss)
        with open(self.log_path, 'a') as f:
            f.write(f'{train_loss}, {val_loss}'+'\n')

        plt.figure()
        plt.plot(self.train_losses, 'x--', label='train')
        plt.plot(self.val_losses, 'x--', label='val')
        plt.legend()
        plt.savefig(self.plot_path)

    def save_checkpoint(self, model, optimizer, epoch, lr_scheduler=None, verbose=1):

        if hasattr(model, 'module'):
            model = model.module

        state = {
            'model_params': model.state_dict(),
            'optim_params': optimizer.state_dict(),
        }
        if lr_scheduler is not None:
            state['scheduler_params'] = lr_scheduler.state_dict()
            
        torch.save(state, os.path.join(self.checkpoints, f'model_{epoch}.pth'))
        if verbose: print(f'Model, optimizer weights on epoch {epoch} saved to {self.checkpoints}')
            
    def load_checkpoint(self, model, epoch, optimizer=None, lr_scheduler=None, verbose=1):
        file_name = os.path.join(self.checkpoints, f'model_{epoch-1}.pth')

        state = torch.load(file_name)
        model.load_state_dict(state['model_params'])

        if optimizer:
            optimizer.load_state_dict(state['optim_params'])
            msg = f'Model, optimizer weights loaded from {file_name}'
        else:
            msg = f'Model weights loaded from {file_name}'

        if lr_scheduler is not None:
            try:
                lr_scheduler.load_state_dict(state['scheduler_params'])
            except:
                print('Learning rate scheduler parameters could not be loaded.')
                
        if verbose: print(msg)
        return model

    def get_current_epoch(self):
        return self.train_losses.shape[0]

def get_n_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
