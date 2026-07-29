"""Model registry — trimmed to the ResShift wavelet (V5) line only.

The V5 chain builds its backbone via ``utils.metrics.get_obj_from_str`` using the
``resshift.model.target`` string in the config
(``...wavelet_wavefront.WaveletWavefrontUNet``),
so it does NOT go through ``_model_dict``. The dicts below are kept only because
``trainers.base``/``forecastors.base``/``main`` import them; they stay empty since no
baseline model is shipped in this clean package.
"""

# ResShift diffusion backbones live under models.resshift.models.* and are
# instantiated by target string, not via these dicts.

_model_dict = {}

_ddpm_dict = {}
