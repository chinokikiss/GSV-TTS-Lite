# Bundled Kaiser-Best interpolation table

`kaiser_best_f32.npz` contains the `half_window` returned by
`resampy 0.4.3: filters.get_filter("kaiser_best")`, cast to FP32 exactly as
the previous GSV-TTS-Lite runtime did before moving the table to the active
PyTorch device.

- Coefficients: 409,601 FP32 values
- Precision: 8,192 samples per zero crossing
- Rolloff: 0.9173473712608761
- SHA-256 of the uncompressed FP32 coefficient bytes:
  `096d7b5d3a0b91f8ef4df04b6609bed24183cd0b0d6e29ae2bbac1ee7da80a89`

The table is data, not a runtime import dependency. The resampling implementation
retains the original interpolation order and FP32 coefficient rounding.
