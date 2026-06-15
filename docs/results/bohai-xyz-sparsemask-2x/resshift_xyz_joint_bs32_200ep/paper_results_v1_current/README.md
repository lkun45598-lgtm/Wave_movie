# Bohai paper-results package v1

This folder contains a paper-style result package generated from existing predictions only. No model was retrained.

## Source

- Dataset root: `/data/Bohai_Sea/process_data_sparsemask_2x`
- Prediction dir: `/data1/user/lz/wave_movie/testouts/Resshift_SparseMask2xObserved_XYZ_MSEAux_BS32_200ep/predictions`
- Case/frame for qualitative figures: `S1_TTTZ_000050`
- Trace/spectrum frames: `1` to `100`

## Generated artifacts

- `tables/table_main_quantitative_current.csv`
- `tables/table_component_region_breakdown.csv`
- `figures/fig_main_qualitative_S1_TTTZ_000050.png`
- `figures/fig_zoom_profile_S1_TTTZ_000050_vz.png`
- `figures/fig_waveform_traces_S1_TTTZ_vz.png`
- `tables/table_waveform_trace_metrics_S1_TTTZ_vz.csv`
- `figures/fig_radial_spectral_error_S1_TTTZ_vz.png`
- `tables/table_radial_spectral_error_S1_TTTZ_vz.csv`

## Interpretation boundary

- Current tables compare linear interpolation and XYZ-joint ResShift only.
- These figures support a preliminary paper-result package, but a full paper still needs unified EDSR/UNet/FNO/SwinIR baselines, clean ablations, robustness tests, and efficiency measurements.
- The spectral plot reports relative error energy versus normalized radial wavenumber. The dashed line marks an approximate sparse-grid Nyquist reference; conclusions should be limited to verifiable frequency bands.
