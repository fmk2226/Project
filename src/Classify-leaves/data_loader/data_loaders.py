import pandas as pd
from torch.utils.data import DataLoader,DistributedSampler
from .dataset import Leafdataset
from torch.utils.data import Subset
from .transforms import transform_train,transform_test,transform_valid
from .split import get_fold_indices

class LeafDataLoader(DataLoader):
    """ Generate training and validation Dataloader for a CSV file

    Args:
        csv_file: Path to train.csv or test.csv
        data_dir: Dataset root directory. CSV & image paths are relative to it
        batch_size: number of images in a single batch
        fold: Zero-based fold number to use as the validation fold
        n_splits: Total number of folds
        seed: Random seed
        shuffle: Whether to shuffle when loading the data or not
        num_workers: Number of worker processes per training process
        rank: Rank of this process in DDP training, 0 for single-process training
        world_size: Number of DDP processes, 1 for single-process training

    Attributes:
        label_to_id: Mapping from class name to integer IDs
        Training iterator
        Valid iterator

    In DDP training, batch_size is the per-process batch size. The training set is split across
    processes by a DistributedSampler (call self.sampler.set_epoch(epoch) every epoch to reshuffle),
    and each process validates on a disjoint 1/world_size slice of the validation set.
    """
    def __init__(self,csv_file,data_dir,batch_size,shuffle=True,fold=0,n_splits=5,num_workers=8,Training=True,seed=42,rank=0,world_size=1):
        df=pd.read_csv(csv_file)
        if Training:
            #creating label map
            classes=sorted(df['label'].unique())
            self.label_to_id={name:i for i,name in enumerate(classes)}

            #separating training set index and validation set index
            train_idx,valid_idx=get_fold_indices(df,fold=fold,n_splits=n_splits,seed=seed)

            train_ds=Leafdataset(csv_file,data_dir,self.label_to_id,transform_train())
            valid_ds=Leafdataset(csv_file,data_dir,self.label_to_id,transform_valid())
            train_ds=Subset(train_ds,train_idx)
            # Unlike DistributedSampler, slicing does not pad the validation set with duplicated samples,
            # so the metrics all-reduced over processes are exact
            valid_ds=Subset(valid_ds,valid_idx[rank::world_size])

            if world_size>1:
                sampler=DistributedSampler(train_ds,num_replicas=world_size,rank=rank,shuffle=shuffle,seed=seed)
                super().__init__(train_ds,batch_size,sampler=sampler,num_workers=num_workers,pin_memory=True,persistent_workers=True)
            else:
                super().__init__(train_ds,batch_size,shuffle,num_workers=num_workers,pin_memory=True,persistent_workers=True)
            self.valid_iter=DataLoader(valid_ds,batch_size,shuffle=False,num_workers=num_workers,pin_memory=True, persistent_workers=True)

        #if testing    
        else:
            test_ds=Leafdataset(csv_file,data_dir,label_to_id=None,transform=transform_test())
            super().__init__(test_ds,batch_size,shuffle=False,num_workers=num_workers,pin_memory=True,persistent_workers=True)

    def split_validation(self):
        """ Get the validation iterator

        Return:
            Validation iterator
        """
        return self.valid_iter