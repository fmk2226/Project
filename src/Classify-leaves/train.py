# TODO: label smoothing - criterion=nn.CrossEntropyLoss(label_smoothing=0.1)
# TODO: warmup + cosine scheduler - timm.scheduler.CosineLRScheduler(warmup_t=...),
#   or torch LinearLR + CosineAnnealingLR chained with SequentialLR
import argparse
import copy
import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from pathlib import Path
import logging

from data_loader.data_loaders import LeafDataLoader
from model.model import LeafNet
from trainer import Trainer,accuracy,top_k_acc
from utils import (set_seed,setup_distributed,cleanup_distributed,is_distributed,is_main_process,
                   get_rank,get_world_size,main_process_first)
from parse_config import ROOT,load_config,init_obj
from logger.logger import setup_logging
from logger.visualization import PrintCallback,TensorBoardCallback

def train_fold(config,fold,device):
    """ Train a new model with one fold of the data for validation.
    
    Args:
        config: Config dict returned by load_config().
        fold: Zero based fold number to use as the validation fold.
        device: Device of this process, returned by setup_distributed().
    
    Returns:
        Best validation accuracy for this fold.
    """
    fold_config=copy.deepcopy(config)
    fold_config['data_loader']['fold']=fold
    fold_config['trainer']['save_dir']=str(Path(config['trainer']['save_dir'])/f'fold{fold}')
    # only rank 0 writes logs, so processes do not write to the same info.log
    if is_main_process():
        setup_logging(fold_config['trainer']['save_dir'])
    logger=logging.getLogger("train")
    logger.info("Starting fold %d",fold)

    rank,world_size=get_rank(),get_world_size()
    # a different seed per rank gives each process different random augmentations;
    # DDP broadcasts rank 0's initial weights, so the model starts identical on every rank
    set_seed(config['seed']+rank)

    # batch_size in config is the global batch size, split evenly across processes
    batch_size=config['data_loader']['batch_size']
    if batch_size%world_size!=0:
        raise ValueError(f"batch_size {batch_size} is not divisible by the number of processes {world_size}")
    data_loader=LeafDataLoader(**{**fold_config['data_loader'],'batch_size':batch_size//world_size},
                               seed=config['seed'],rank=rank,world_size=world_size)
    valid_data_loader=data_loader.split_validation()

    # rank 0 downloads the pretrained weights first, the other ranks then load them from the cache
    with main_process_first():
        model=LeafNet(**config['arch'])
    if is_distributed():
        if config.get('distributed',{}).get('sync_bn',False) and device.type=='cuda':
            model=nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model=DDP(model.to(device),device_ids=[device.index] if device.type=='cuda' else None)
    else:
        model=model.to(device)
    criterion=nn.CrossEntropyLoss()
    optimizer=init_obj(config,'optimizer',torch.optim,model.parameters())
    lr_scheduler=init_obj(config,'lr_scheduler',torch.optim.lr_scheduler,optimizer,T_max=config['trainer']['epochs'])

    callbacks=[]
    if is_main_process():
        callbacks=[PrintCallback(),TensorBoardCallback(Path(fold_config['trainer']['save_dir'])/"tensorboard",hist_every=fold_config["tensorboard"]["hist_every"])]

    trainer=Trainer(model,criterion,[accuracy,top_k_acc],optimizer,fold_config,device,data_loader,valid_data_loader,lr_scheduler,callbacks=callbacks)
    trainer.train()
    return trainer.best_acc

def main(config,device):
    torch.backends.cudnn.benchmark=True
    model_name,n_splits=config['arch']['model_name'],config['data_loader']['n_splits']
    if not is_distributed() and torch.cuda.device_count()>1:
        print(f"Warning: {torch.cuda.device_count()} GPUs found but only {device} is used. "
              f"Launch with `torchrun --nproc_per_node={torch.cuda.device_count()} train.py` to train on all of them.")

    best_accs=[]
    for fold in range(n_splits):
        best_accs.append(train_fold(config,fold,device))

    if not is_main_process():
        return
    print(f"===== {model_name} {n_splits}-fold summary =====")
    for fold,acc in enumerate(best_accs):
        print(f"    fold {fold}: {acc:.4f}")
    print(f"    mean  : {sum(best_accs)/len(best_accs):.4f}")

if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Train a leaf classifier')
    parser.add_argument('-c','--config',default=str(ROOT/'config.yaml'),help='path to config.yaml')
    parser.add_argument('--arch',help='timm model name, overrides arch.model_name')
    parser.add_argument('--lr',type=float,help='overrides optimizer.args.lr')
    parser.add_argument('--epochs',type=int,help='overrides trainer.epochs')
    args=parser.parse_args()
    device=setup_distributed()
    try:
        main(load_config(args),device)
    finally:
        cleanup_distributed()