import numpy as np
import torch
from torch.utils.data import DistributedSampler
from utils import inf_loop,MetricTracker,is_main_process,unwrap_model,broadcast_buffers
from pathlib import Path
import time

class Trainer:
    """ Trainer Class

    In DDP training, every process builds its own Trainer. Metrics are averaged over all processes
    at the end of each epoch, and only rank 0 saves checkpoints.

    Args:
        model: PyTorch model to train, optionally wrapped in DistributedDataParallel.
        criterion: Loss function.
        metric_ftns: Named metric functions, such as accuracy & top k accuracy.
        optimizer: Initialized optimizer for the model.
        config: config.json.
        device: CUDA device for training.
        data_loader: Training DataLoader.
        valid_data_loader: Optional validation DataLoader.
        lr_scheduler: Optional learning-rate scheduler.
        len_epoch: Batches per epoch. Defaults to len(data_loader); when specified, the loader is wrapped in an endless iterator.
        callbacks: Optional sequence of callbacks notified. In DDP training, pass them on rank 0 only.

    Attributes:
        epochs: Total training epochs.
        start_epoch: Starting epoch, initialized to 1.
        label_to_id: Mapping from class name to integer IDs
        do_validation: Whether validation data is available.
        log_step: Logging interval in batches.
        train_metrics: Tracker for training loss and metrics.
        valid_metrics: Tracker for validation loss and metrics.
        best_acc: Best validation accuracy
        checkpoint_dir: Folder for saving checkpoints
        callbacks: List of registered callbacks, empty by default.
    """
    def __init__(self,model,criterion,metric_ftns,optimizer,config,device,data_loader,
                 valid_data_loader=None,lr_scheduler=None,len_epoch=None,callbacks=None):
        self.model=model
        self.criterion=criterion
        self.metric_ftns=metric_ftns
        self.optimizer=optimizer
        self.config=config
        self.epochs=config["trainer"]["epochs"]
        self.start_epoch=1
        self.device=device
        self.data_loader=data_loader
        self.label_to_id=data_loader.label_to_id
        sampler=getattr(data_loader,'sampler',None)
        self.train_sampler=sampler if isinstance(sampler,DistributedSampler) else None
        if len_epoch is None:
            self.len_epoch=len(self.data_loader)
        else:
            self.data_loader=inf_loop(data_loader)
            self.len_epoch=len_epoch
        self.valid_data_loader=valid_data_loader
        self.do_validation=valid_data_loader is not None
        self.lr_scheduler=lr_scheduler
        self.log_step=int(np.sqrt(data_loader.batch_size))

        metric_names=[metric.__name__ for metric in self.metric_ftns]
        self.train_metrics=MetricTracker("loss",*metric_names)
        self.valid_metrics=MetricTracker("loss",*metric_names)

        self.best_acc=0.0
        self.checkpoint_dir=Path(config['trainer']['save_dir'])
        if is_main_process():
            self.checkpoint_dir.mkdir(parents=True,exist_ok=True)
        # TODO: AMP - create self.scaler=torch.amp.GradScaler('cuda') here
        
        self.callbacks=list(callbacks or [])

    def _notify(self,hook,**kwargs):
            """ Call the named hook on each callback, passing this trainer and the event arguments. """
            for callback in self.callbacks:
                getattr(callback,hook)(self,**kwargs)

    def _train_epoch(self,epoch):
        """ Train the model for one epoch, then validate if a validation loader is given.
        
        Args:
            epoch: Current epoch number, starting from 1.

        Returns:
            A dict of average training loss and metrics.
            if validation is available, validation loss and metrics are also reported.
        """
        self.model.train()
        self.train_metrics.reset()
        if self.train_sampler is not None:
            # reshuffle the data split across processes differently every epoch
            self.train_sampler.set_epoch(epoch)
        for batch_idx,(X,y) in enumerate(self.data_loader):
            X,y=X.to(self.device),y.to(self.device)
            self.optimizer.zero_grad()
            # TODO: AMP - wrap forward & loss in torch.autocast('cuda',dtype=torch.float16),
            #   then use self.scaler.scale(loss).backward(), self.scaler.step(self.optimizer), self.scaler.update()
            #   (use torch.amp, torch.cuda.amp is deprecated)
            y_hat=self.model(X)
            loss=self.criterion(y_hat,y)
            loss.backward()
            self.optimizer.step()
            n=X.shape[0]
            self.train_metrics.update('loss',loss.item(),n)
            for met in self.metric_ftns:
                self.train_metrics.update(met.__name__,met(y_hat,y),n)
            self._notify("on_batch_end",epoch=epoch,batch_idx=batch_idx,loss=loss.item())   
            if batch_idx+1==self.len_epoch:
                break
        self.train_metrics.all_reduce(self.device)
        log=self.train_metrics.result()
        if self.do_validation:
            val_log=self._valid_epoch(epoch)
            log.update(**{'val_'+k:v for k,v in val_log.items()})
        # TODO: warmup + per-batch cosine - move scheduler step into the batch loop
        #   (e.g. timm CosineLRScheduler: step_update(num_updates) per batch instead of step() per epoch)
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()
        return log

    def _valid_epoch(self,epoch):
        """ Evaluate the model on validation set without updating weights.
        
        Args:
            epoch: Current epoch number, starting from 1

        Returns:
            A dict of average validation loss and metrics.
        """
        # Without SyncBatchNorm, each rank's BN running statistics diverge after the last training batch.
        # Use rank 0's buffers on every rank, so the validation shards all evaluate the model rank 0 saves.
        broadcast_buffers(self.model,src=0)
        # Bypass the DDP wrapper: ranks may get different numbers of validation batches,
        # and DDP's forward can run collectives (buffer broadcast) that would then hang
        model=unwrap_model(self.model)
        model.eval()
        self.valid_metrics.reset()
        with torch.no_grad():
            for batch_idx,(X,y) in enumerate(self.valid_data_loader):
                X,y=X.to(self.device),y.to(self.device)
                y_hat=model(X)
                loss=self.criterion(y_hat,y)
                n=X.shape[0]
                self.valid_metrics.update('loss',loss.item(),n)
                for met in self.metric_ftns:
                    self.valid_metrics.update(met.__name__,met(y_hat,y),n)
        self.valid_metrics.all_reduce(self.device)
        return self.valid_metrics.result()

    def _save_checkpoint(self,epoch,save_best=False):
        """ Save the training state to checkpoint-last.pth, and to model_best.pth if save_best is True.
        
        Args:
            epoch: Current epoch number.
            save_best: Whether this epoch has the best validation accuracy so far.
        """
        if not is_main_process():
            return
        #Unwrap DistributedDataParallel to save weights without the "module." prefix
        model=unwrap_model(self.model)
        state={
            'epoch':epoch,
            'state_dict':model.state_dict(),
            'optimizer':self.optimizer.state_dict(),
            'lr_scheduler':self.lr_scheduler.state_dict() if self.lr_scheduler is not None else None,
            'best_acc':self.best_acc,
            'label_to_id':self.label_to_id,
            'config':self.config
        }
        torch.save(state,self.checkpoint_dir/'checkpoint-last.pth')
        if save_best:
            torch.save(state,self.checkpoint_dir/'model_best.pth')

    def _resume_checkpoint(self,resume_path):
        pass
    
    def train(self):
        """ Train one fold, save checkpoints, and notify callbacks of epoch and training completion. """
        try:
            for epoch in range(self.start_epoch,self.epochs+1):
                start=time.perf_counter()
                log=self._train_epoch(epoch)
                elapsed=time.perf_counter()-start
                is_best=self.do_validation and log["val_accuracy"]>self.best_acc
                if is_best:
                    self.best_acc=log['val_accuracy']
                self._save_checkpoint(epoch,save_best=is_best)
                self._notify("on_epoch_end",epoch=epoch,log=log,elapsed=elapsed,is_best=is_best)
        finally:
            self._notify("on_train_end")