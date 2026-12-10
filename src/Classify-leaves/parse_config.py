import timm
import yaml
from pathlib import Path
from datetime import datetime

ROOT=Path(__file__).resolve().parent

def load_config(args):
    """ Read the yaml config, apply command Line overrides, and prepare the save folder.

    Args:
        args: Parsed command line arguments.
    
    Returns:
        config: Dictionary containing the configuration for training.
    """
    with open(args.config,encoding='utf-8') as f:
        config=yaml.safe_load(f)

    # override config with command line arguments
    if args.arch is not None:
        config['arch']['model_name']=args.arch
    if args.lr is not None:
        config['optimizer']['args']['lr']=args.lr
    if args.epochs is not None:
        config['trainer']['epochs']=args.epochs
    if args.folds is not None:
        config['trainer']['folds']=args.folds
    if args.amp is not None:
        config['trainer']['amp']=args.amp
    if args.run is not None:
        config['trainer']['run']=args.run

    # Set training folds to all available folds if not specified
    folds=config['trainer'].get('folds')
    if folds is None:
        folds=list(range(config['data_loader']['n_splits']))
    config['trainer']['folds']=folds

    # Generate a timestamp-based run ID if not specified
    run=config['trainer'].get('run')
    if run is None:
        run=datetime.now().strftime('%m%d_%H%M%S')
    config['trainer']['run']=str(run)

    # Retrieve data transformation configuration
    transforms_config=config['transforms']
    # get normalization from timm if config['transforms']['normalize'] is null
    if transforms_config.get('normalize') is None:
        pretrained_cfg=timm.get_pretrained_cfg(config['arch']['model_name'])
        transforms_config['normalize']={'mean':list(pretrained_cfg.mean),'std':list(pretrained_cfg.std)}

    # prepare the save folder and update paths in the config
    for key in ('csv_file','data_dir'):
        config['data_loader'][key]=str((ROOT/config['data_loader'][key]).resolve())
    save_dir=(ROOT/config['trainer']['save_dir']/config['trainer']['run']/config['arch']['model_name']).resolve()
    save_dir.mkdir(parents=True,exist_ok=True)
    config['trainer']['save_dir']=str(save_dir)

    # save a copy of the config for reproducibility
    with open(save_dir/'config.yaml','w',encoding='utf-8') as f:
        yaml.safe_dump(config,f,sort_keys=False,allow_unicode=True)
    return config

def init_obj(config,name,module,*args,**kwargs):
    """ Create an object from config[name], which has a 'type' and its 'args'.
    
    Args:
        config: Dictionary containing the configuration.
        name: Key in the config dictionary to look for the object type and args.
        module: Module that contains the class, such as torch.optim.
        *args: Positional arguments passed before the config args.
        **kwargs: Additional keyword arguments that are not in the config file.

    Returns:
        getattr(module,config[name]['type'])(*args,**config[name]['args'],**kwargs)
    """
    module_name=config[name]['type']
    module_args=dict(config[name]['args'])      # shallow copy to avoid modifying the original config
    module_args.update(kwargs)
    return getattr(module,module_name)(*args,**module_args)