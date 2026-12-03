# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

Documentation figures moved to SEC. The detector, its weights, the training crops and the default processing chain (`run_chain`, AGC) are unchanged.

### Added

- `src/03c_plot_gain_comparison.py` and `figures/gain_agc_vs_sec.png`: AGC against SEC on the 1.5 GHz pipe and the committed 400 MHz field scene, with RMS over traces against time. Test in `test/03c_test_gain_comparison.py`.
- `--gain {agc,sec}`, `--velocity-m-ns` and `--attenuation-db-m` in `src/03a_plot_preprocessing.py` (default stays AGC). For the simulated pipe the SEC velocity defaults to c/√εr of the case.
- `--figure-gain {sec,agc}` in `src/05a_render_synthetic.py`, for the background of `figures/synthetic_boxes_check.png` only; `process_scene_array(gain="sec", velocity_m_ns=...)` and `scene_sec_velocity_m_ns`. The default `process_scene_array` call is still the AGC training chain, bit for bit (test added).
- `make gain-figure` and `make synth-figures`.

### Changed

- `figures/preprocessing_steps_sim.png` (Figure 2 in `index.html`): last panel SEC (2 dB/m, 0.122 m/ns) instead of AGC. `make figures-sim` now passes `--gain sec`.
- `figures/synthetic_boxes_check.png` (Figure 3): same boxes, drawn on SEC records.

### Documentation

- `index.html`: captions of Figures 2 and 3, a sentence on the two gains in Methods, and Figure 8 with its paragraph in the lesson learned. `README.md`, `gpr_signal_processing.md` and `MODEL_CARD.md` point to the new figure.

## [2.0.1] - YYYY-MM-DD

Documentation only. Code, figures and results are unchanged.

### Documentation

- Lesson learned: the detector was trained on AGC-style images and SEC, now the default in the API and UI, was compared on 2 scans only. Added to `index.html` (Interpretation and Future work), `MODEL_CARD.md` (Limitations), `README.md` and `gpr_signal_processing.md`.

## [2.0.0] - 2026-12-03

From detections to buried circles and plan maps. The detector, its weights and the default processing chain are unchanged.

### Added

- `src/09a_hyperbola_fit.py`: turns a detection box into a circle. Envelope picks inside the box, a direct-wave time reference, a robust circle fit (x₀, top depth, centre depth, radius, with 1-sigma uncertainties and a status), two refinement passes clipped to the box, edge-pick rejection, and a free-velocity cross-check. Monostatic and bistatic travel-time models.
- Plausibility checks after the final fit in `circles_from_detections`: a top on the surface bound gives `poor_fit`, a radius larger than half the box or a centre below the record gives `radius_unresolved`; every result carries a `reason` key (null when the status is `ok`). Only status and reason change, never the fitted values.
- `src/09b_validate_circle_fit.py`: validation of the circle fit on simulations at three levels (true travel times, ground-truth box, detector box), split by soil type, with `results/circle_fit_validation.csv`, `figures/circle_fit_errors.png` and `figures/circle_fit_example.png`. `--migration` adds the migration check and `--gain-compare` compares AGC and SEC images for the detector.
- `src/09c_migration.py`: constant-velocity Stolt (F-K) migration after detection, a Kirchhoff reference, the depth axis, `migrate_record` and `focus_points`.
- `run_chain` in `src/02b_preprocessing.py`: runs any subset of the processing steps (time zero, dewow, background removal, band-pass, gain) in the fixed order and reports what ran with which parameters.
- `gain_sec` (spreading and exponential compensation), `sec_curve` and `attenuation_db_m_from_soil` in `src/02b_preprocessing.py`. SEC keeps relative amplitudes between traces; `run_chain(gain_method="sec")` selects it.
- `src/10a_plan_view.py`: places circles on a map from per-trace GNSS (UTM via pyproj) or a grid of straight lines, estimates the crossing angle from the free-velocity fit, links circles on neighbouring lines into linear features, and writes `results/plan_view_points.csv`, `results/plan_view_features.geojson` and `figures/plan_view.png`. A synthetic demo always runs; `--usgs` adds the USGS lines present in `data/raw/`.
- Tests: `test/09a_test_hyperbola_fit.py`, `test/09c_test_migration.py`, `test/10a_test_plan_view.py` (34 new tests).
- Makefile targets `fit-validate`, `migration` and `plan-view` (`USGS=1`).
- Documentation: "From hyperbola to circle" in `gpr_basics.md`; "Processing steps and their order" (with AGC versus SEC) and "Migration after detection" in `gpr_signal_processing.md`; this changelog and `docs/releases/v2.0.0.md`.

### Changed

- The default processing chain output is unchanged: `run_chain` with every step and AGC equals the chain used for the training crops and the web samples bit for bit, checked by a test on the sample scene. The web-sample golden files do not change.
- `environment-gprmax.yml` adds `pyproj` for the plan view, and `onnxruntime` and `opencv-python-headless` (pip, same pins as GPRadar-API) for the detector level of 09b. Training still needs `gprdet`.
- `make fit-validate` runs the detector in `gprMax-v4` when onnxruntime imports there, falls back to `gprdet` otherwise, and always runs the AGC/SEC gain comparison (`results/gain_comparison.csv`). `make fit-validate` and `make migration` run twice: on the committed data, which alone writes `results/*.csv` and the figures, and, when the full scenes are present, with `09b --full`, which writes only `results/*_full.csv`. `results/circle_fit_validation.csv` gains a `reason` column after `status`.
- `README.md`, `MODEL_CARD.md` (limitations: constant velocity; radius unreliable on layered soil at any size and on homogeneous soil beyond the pipe-study error; no detections on the 1.5 GHz pipe study) and `CITATION.cff` (version 2.0.0).

## [1.0.0] - 2026-11-16

First release: gprMax simulations, the processing chain checked against GPRPy, the locked Mendeley split, synthetic and real YOLO training, the locked-test evaluation, the ONNX export of the shipped YOLO11n detector, and the web demo samples.

[Unreleased]: https://github.com/hectorvh/GPRadar/compare/v2.0.1...HEAD
[2.0.1]: https://github.com/hectorvh/GPRadar/compare/v2.0.0...v2.0.1
[2.0.0]: https://github.com/hectorvh/GPRadar/compare/v1.0.0...v2.0.0
[1.0.0]: https://github.com/hectorvh/GPRadar/releases/tag/v1.0.0
