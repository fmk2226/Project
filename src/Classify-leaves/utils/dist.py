import os
from contextlib import contextmanager
import torch
import torch.distributed as dist

__all__=['setup_distributed','cleanup_distributed','is_distributed','get_rank','get_world_size',
         'is_main_process','barrier','main_process_first','broadcast_buffers','unwrap_model']

def setup_distributed():
    """ Initialize the process group when launched by torchrun, and pick this process's device.

    torchrun sets RANK, LOCAL_RANK and WORLD_SIZE. Without them (plain `python train.py`),
    training runs in a single process on cuda:0, or on CPU if no GPU is available.

    Returns:
        device: Device that this process trains on.
    """
    if int(os.environ.get('WORLD_SIZE',1))<=1:
        return torch.device('cuda',0) if torch.cuda.is_available() else torch.device('cpu')

    local_rank=int(os.environ['LOCAL_RANK'])
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device=torch.device('cuda',local_rank)
    else:
        device=torch.device('cpu')
    # NCCL is the fastest backend for GPUs, but it is not available on Windows
    backend='nccl' if device.type=='cuda' and dist.is_nccl_available() else 'gloo'
    dist.init_process_group(backend=backend)
    return device

def cleanup_distributed():
    """ Destroy the process group if one was initialized. """
    if dist.is_initialized():
        dist.destroy_process_group()

def is_distributed():
    """ Return True if training runs with more than one process. """
    return dist.is_initialized() and dist.get_world_size()>1

def get_rank():
    """ Return the global rank of this process, 0 when not distributed. """
    return dist.get_rank() if dist.is_initialized() else 0

def get_world_size():
    """ Return the number of training processes, 1 when not distributed. """
    return dist.get_world_size() if dist.is_initialized() else 1

def is_main_process():
    """ Return True on rank 0, the process that logs and saves checkpoints. """
    return get_rank()==0

def barrier():
    """ Wait until every process reaches this point. No-op when not distributed. """
    if is_distributed():
        dist.barrier()

@contextmanager
def main_process_first():
    """ Let rank 0 run the block first, e.g. to download pretrained weights into the cache,
    then let the other ranks run it and read from the cache.
    """
    if not is_main_process():
        barrier()
    yield
    if is_main_process():
        barrier()

def broadcast_buffers(model,src=0):
    """ Copy the buffers of rank src, such as BatchNorm running statistics, to every process.

    DDP only broadcasts buffers at the start of each training forward, so after the last batch
    every rank holds its own running statistics. Call this on all ranks before validating.
    No-op when not distributed.

    Args:
        model: Model which may be wrapped in DistributedDataParallel.
        src: Rank whose buffers are kept.
    """
    if not is_distributed():
        return
    for buffer in unwrap_model(model).buffers():
        dist.broadcast(buffer,src=src)

def unwrap_model(model):
    """ Return the model inside a DistributedDataParallel / DataParallel wrapper.

    Args:
        model: Model which may be wrapped.

    Returns:
        The underlying model, whose state_dict keys have no "module." prefix.
    """
    return model.module if isinstance(model,(torch.nn.parallel.DistributedDataParallel,torch.nn.DataParallel)) else model
