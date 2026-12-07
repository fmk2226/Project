from torchvision import transforms

def build_transform(transforms_config,train=True):
    """ Build data augmentation from config.yaml: resize image, listed augmentations in order, then tensor & normalize.
    
    Args:
        transforms_config: The 'transforms' section from config.yaml, with image_size, normalize and train.
        train: Boolean determines whether to use the train data augmentation or not.

    Returns:
        A transforms.Compose
    """
    image_size=transforms_config['image_size']
    steps=[transforms.Resize((image_size,image_size))]
    for aug in (transforms_config['train'] if train else []):
        args=dict(aug.get('args',{}))
        if 'interpolation' in args:
            args['interpolation']=transforms.InterpolationMode(args['interpolation'])
        step=getattr(transforms,aug['type'])(**args)
        if 'p' in aug:
            step=transforms.RandomApply([step],p=aug['p'])
        steps.append(step)
    steps+=[transforms.ToTensor(),transforms.Normalize(**transforms_config['normalize'])]
    return transforms.Compose(steps)