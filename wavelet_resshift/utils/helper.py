import copy
import os
import yaml
import torch
import logging
import numpy as np


def set_seed(seed):
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)


def set_device(cuda, device):
    if cuda is True and torch.cuda.is_available():
        torch.cuda.set_device(device=device)


def load_config(args):
    with open(args['config'], 'r') as stream:
        config = yaml.load(stream, yaml.FullLoader)
    for k, v in config.items():
        args[k] = v
    return args


def prepare_entrypoint_config(args, cli_mode, *, single_process=False):
    """Apply CLI mode semantics after loading the YAML configuration.

    YAML files contain a default ``mode`` for training, but an explicit CLI
    mode must take precedence.  Single-process entry points also need to turn
    off DDP configuration because they do not initialize a process group.
    The input mapping is copied so callers can safely retain the loaded YAML.
    """
    resolved = copy.deepcopy(args)
    resolved["mode"] = str(cli_mode)

    data_args = resolved.setdefault("data", {})
    if cli_mode == "predict":
        data_args["predict_only"] = True
    else:
        data_args.pop("predict_only", None)

    train_args = resolved.setdefault("train", {})
    if (
        single_process
        and train_args.get("distribute", False)
        and str(train_args.get("distribute_mode", "DDP")).upper() == "DDP"
    ):
        train_args["distribute"] = False

    return resolved


def resolve_predict_checkpoint_path(args, saving_path):
    """Resolve an inference checkpoint without treating resume paths as default."""
    train_args = args.get("train", {})
    explicit_predict_ckpt = train_args.get("predict_ckpt_path", "")
    return explicit_predict_ckpt or os.path.join(saving_path, "best_model.pth")


def save_config(args, saving_path):
    with open(os.path.join(saving_path, 'config.yaml'), 'w') as f:
        yaml.dump(args, f)


def get_dir_path(args, create_dir=True):
    """直接使用 log_dir 作为输出目录，不再创建子目录"""
    path = args['log']['log_dir']
    if create_dir:
        os.makedirs(path, exist_ok=True)
    return path, os.path.basename(path)


def set_up_logger(args):
    log_dir, dir_name = get_dir_path(args)
    logging.basicConfig(
        format="%(asctime)s %(levelname)-8s %(message)s",
        level=logging.INFO,
        datefmt="%Y-%m-%d %H:%M:%S",
        filename=os.path.join(log_dir, "train.log"),
    )

    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)-8s %(message)s")
    console.setFormatter(formatter)
    logging.getLogger("").addHandler(console)
    logging.info("Saving logs in: {}".format(log_dir))

    return log_dir, dir_name
