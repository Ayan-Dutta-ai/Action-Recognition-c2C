import os

DIR_PATH = os.path.dirname(os.path.realpath(__file__))


def get_model(train_dataset, config):
    if config.framework == 'vm':
        if config.method == 'c2c_vanilla':
            from models.vm_models.c2c import C2C
            model = C2C(train_dataset, config)
            return model
        elif config.method == 'c2c_enhance':
            from models.vm_models.c2c import C2C
            model = C2C(train_dataset, config)
            return model
        elif config.method == 'c2c_opmc':
            raise NotImplementedError("c2c_opmc is currently implemented for the VLM framework only.")
        else:
            raise NotImplementedError
    elif config.framework=='vlm':
        if config.method == 'c2c_vanilla':
            from models.vlm_models.custom_clip_c2c import build_model
            model = build_model(train_dataset, config)
            return model
        elif config.method == 'c2c_enhance':
            from models.vlm_models.custom_clip_c2c import build_model
            model = build_model(train_dataset, config)
            return model
        elif config.method == 'c2c_opmc':
            from models.vlm_models.c2c_opmc import build_model
            model = build_model(train_dataset, config)
            return model
        elif config.method == 'c2c_opmc_enhanced':
            # Same model architecture as c2c_opmc; only the training-loss recipe
            # differs (adds cutmix + HSIC + conditional + extended unseen-pair).
            from models.vlm_models.c2c_opmc import build_model
            model = build_model(train_dataset, config)
            return model
        else:
            raise NotImplementedError
    else:
        raise NotImplementedError

