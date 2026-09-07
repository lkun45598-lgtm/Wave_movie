from .fno import FNO2d
from .unet import UNet2d
from .edm import EDM_net
from .sr_baselines import D2UNet, DRCT, EDSR, HAT, MWCNN, RCAN, SwinIR


_model_dict = {
    "FNO2d": FNO2d,
    "UNet2d": UNet2d,
    "EDM": EDM_net,
    "EDSR": EDSR,
    "RCAN": RCAN,
    "MWCNN": MWCNN,
    "D2UNet": D2UNet,
    "SwinIR": SwinIR,
    "HAT": HAT,
    "DRCT": DRCT,
}
