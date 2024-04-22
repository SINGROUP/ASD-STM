import sys
import os
import time
import numpy as np
import h5py
import matplotlib.pyplot as plt

import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn

import asdstm.preprocessing as preprocessing
import asdstm.utils as utils


class SPMDataset(Dataset):
    '''
    Pytorch dataset for STM+AFM data using HDF5 database.
    Arguments:
        hdf5_path: str. Path to HDF5 database file.
        mode: 'train', 'val', or 'test'. Which dataset to use.
        scan: 'afm' or 'stm'.
    '''
    def __init__(self, hdf5_path, mode='train', scan=None, height=None):
        self.hdf5_path = hdf5_path
        self.mode = mode
        self.scan = scan
        if self.mode not in ['train', 'val', 'test']:
            raise ValueError(f'mode should be one of "train", "val", or "test", but got {self.mode}')
        self.height = height

    def __len__(self):
        with h5py.File(self.hdf5_path, 'r') as f:
            length = len(f[self.mode]['X'])
        return length

    def __getitem__(self, idx):
        with h5py.File(self.hdf5_path, 'r') as f:
            dataset = f[self.mode]
            X = dataset['X'][idx]
            Y = dataset['Y'][idx] if 'Y' in dataset.keys() else []
            xyz = dataset['xyz'][idx]
            if self.scan == 'stm':
                X = X[0]
            if self.scan == 'afm':
                X = X[1]
            if isinstance(self.height, int) and self.scan:
                X = X[:, :, self.height]
            if isinstance(self.height, int) and not self.scan:
                X = X[:, :, :, self.height]
            if self.height == 'random':
                h = np.random.randint(6, X.shape[-1])
                X = X[:, :, h]
        return X, Y, xyz

    def _unpad_xyz(self, xyz):
        return xyz[xyz[:,-1] > 0]


class Trainer():
    def __init__(self,
                 model,
                 optimizer,
                 criterion,
                 train_set,
                 validation_set,
                 test_set,
                 preprocess_fn=None,
                 model_path='./tmp/',
                 dataloader_args={'batch_size': 30,
                                  'num_workers': 1,
                                  'pin_memory': False,
                                  'shuffle': True},
                 device='cuda',
                 print_interval=100,
                 timing=False
                 ):

        self.train_set = train_set
        self.validation_set = validation_set
        self.test_set = test_set

        self.train_loader = DataLoader(self.train_set, **dataloader_args)
        self.validation_loader = DataLoader(self.validation_set, **dataloader_args)
        self.test_loader = DataLoader(self.test_set, **dataloader_args)
        self.preprocess_fn = preprocess_fn

        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device

        self.print_interval = print_interval
        self.timing = timing

        self.model_path = model_path
        self.logger = utils.Logger(self.model_path)
        self.start_epoch = self.logger.get_current_epoch()
        if self.start_epoch > 1:
            self.model = self.logger.load_checkpoint(self.model, self.start_epoch, self.optimizer)

    def train(self, epochs):
        for epoch in range(self.start_epoch, epochs):
            start = time.time()
            training_loss = self.train_epoch()
            validation_loss = self.get_validation_accuracy()
            self.logger.save_checkpoint(self.model, self.optimizer, epoch)
            self.logger.log_epoch(training_loss, validation_loss)
            print(f"Epoch {epoch+1:4}/{epochs}, time: {time.time()-start:.2f} s, train_loss: {training_loss:.2e}, val_loss: {validation_loss:.2e}")

    def train_epoch(self):
        epoch_loss = []

        if self.timing: 
            if self.device == 'cuda': torch.cuda.synchronize()
            t1 = time.time()
        epoch_start = time.time()

        for i, batch in enumerate(self.train_loader):

            if self.timing:
                if self.device == 'cuda': torch.cuda.synchronize()
                t2 = time.time()

            #X, Y = preprocessing.preprocess_data(batch, self.transform)
            if self.preprocess_fn:
                X, Y = self.preprocess_fn(batch)

            if self.timing:
                if self.device == 'cuda': torch.cuda.synchronize()
                t3 = time.time()

            X, Y = self.batch_to_device((X, Y))

            if self.timing:
                if self.device == 'cuda': torch.cuda.synchronize()
                t4 = time.time()

            pred = self.model(X)

            if self.timing:
                if self.device == 'cuda': torch.cuda.synchronize()
                t5 = time.time()

            loss = self.criterion(pred, Y)
            epoch_loss.append(loss.item())
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            if self.timing:
                if self.device == 'cuda': torch.cuda.synchronize()
                t6 = time.time()

            if i % self.print_interval == 0 or i == len(self.train_loader)-1:
                eta = (time.time() - epoch_start) / (i + 1) * ((len(self.train_loader)) - (i + 1))
                mean_loss = np.mean(epoch_loss[max(0, i-self.print_interval):i+1])
                if self.timing:
                    msg = f"Training batch {i+1:4}/{len(self.train_loader)}, loss: {mean_loss:.2e}, eta: {eta:.2f} s"
                else:
                    msg = f"Training batch {i+1:4}/{len(self.train_loader)}, loss: {mean_loss:.2e}, eta: {eta:.2f}"
                print(msg)

            if self.timing:
                if self.device == 'cuda': torch.cuda.synchronize()
                load = t2-t1
                pre = t3-t2
                fw = t5-t4
                bw = t6-t5

                t1 = time.time()
                print(f"load {load:.3f}, pre {pre:.3f}, fw {fw:.3f}, bw {bw:.3f}")
                
        loss = np.mean(epoch_loss)
        return loss

    def get_validation_accuracy(self):
        epoch_loss = []
        with torch.no_grad():
            for i, batch in enumerate(self.validation_loader):
                #X, Y = preprocessing.preprocess_data(batch, self.transform)
                if self.preprocess_fn:
                    X, Y = self.preprocess_fn(batch)
                X = X.to(self.device)
                Y = Y.to(self.device)

                pred = self.model(X)
                loss = self.criterion(Y, pred)
                epoch_loss.append(loss.item())
                if i % self.print_interval == 0 or i == self.print_interval - 1:
                    print(f"Validation batch {i+1:4}/{len(self.validation_loader)}, loss: {np.mean(epoch_loss[max(i-self.print_interval, 0):]):.2e}")
            loss = np.mean(epoch_loss)
            return loss

    def batch_to_device(self, batch):
        X, Y = batch
        X = X.to(self.device)
        Y = Y.to(self.device)
        return X, Y

    def save_final_model(self):
        torch.save(self.model, os.path.join(self.model_path, 'model.pth'))

    def get_test_loss(self):
        epoch_loss = []
        with torch.no_grad():
            for i, batch in enumerate(self.test_loader):
                #X, Y = preprocessing.preprocess_data(batch, self.transform)
                if self.preprocess_fn:
                    X, Y = self.preprocess_fn(batch)
                X = X.to(self.device)
                Y = Y.to(self.device)

                pred = self.model(X)
                loss = self.criterion(Y, pred)
                epoch_loss.append(loss.item())
                if i % self.print_interval == 0 or i == self.print_interval - 1:
                    print(f"Test batch {i+1:4}/{len(self.test_loader)}, loss: {np.mean(epoch_loss[max(i-self.print_interval, 0):]):.2e}")
            loss = np.mean(epoch_loss)
            np.savetxt(f'{self.model_path}/test_loss.txt', np.array([loss]))
        return loss

    def make_predictions(self, batches=1):
        pred_dir = os.path.join(self.model_path, 'predictions')
        if not os.path.exists(pred_dir):
            os.mkdir(pred_dir)

        with torch.no_grad():
            for ib, batch in enumerate(self.test_loader):
                if ib == batches: break
                if self.preprocess_fn:
                    X, Y, xyz = self.preprocess_fn(batch, testing=True)
                X = X.to(self.device)
                Y = Y.to(self.device)
                pred = self.model(X)

                for i, (x, p, t) in enumerate(zip(X, pred, Y)):
                    p = p.to('cpu')[0]
                    t = t.to('cpu')[0]
                    x = x.to('cpu')[0]

                    fig, (ax1, ax2, ax3) = plt.subplots(nrows=1, ncols=3, figsize=(12,5))

                    error = (p-t).abs().mean()/(t.max()-t.min())
                    l = self.criterion(t, p)
                    vmax = max(np.abs([p.max(), p.min()]))
                    vmin = 0

                    ax1.imshow(x, cmap='gray', origin='lower')
                    ax1.set_title('STM')
                    ax2.imshow(p, cmap='viridis', origin='lower')#, vmin=vmin, vmax=vmax)
                    ax2.set_title(f'Prediction, error: {error:.3f}, loss: {l:.2e}')
                    ax3.imshow(t, cmap='viridis', origin='lower')#, vmin=vmin, vmax=vmax)
                    ax3.set_title('Reference')
                    plt.savefig(f'{pred_dir}/disk_pred_{ib*30+i}.jpg')
                    plt.close()

                    xyz_i = xyz[i]
                    np.savetxt(f'{pred_dir}/{i+ib*30:03}.xyz', xyz_i)
