# Signal processing

A B-scan is one array shaped `(samples, traces)`. Each column is one trace. Sample spacing `dt` is in seconds. Travel time, velocity and the hyperbola that this processing leaves in the image are in [gpr_basics.md](gpr_basics.md). Three tools touch the array, and they do different jobs.

**gprMax** solves Maxwell's equations on a grid with the finite-difference time-domain method. The input file states the domain, the cell size, the materials (εr, σ, μr), a source waveform and a receiver. A Ricker pulse is the usual source. Stepping the antenna writes one trace per position; merging those traces makes the B-scan. The stored quantity here is the electric field Ez, in volts per metre, already a floating-point time series. gprMax does not denoise. It is the source of the synthetic profiles in `data/sim/`.

**SciPy** is the numerical library behind `src/02b_preprocessing.py`. It is not a GPR program. A running mean and a running RMS use `scipy.ndimage.uniform_filter1d`. The band-pass uses `scipy.signal.butter` (a Butterworth filter, second-order sections) and `sosfiltfilt`, which runs the filter forwards and backwards so the pulse does not move in time. NumPy holds the arrays. Every step copies the input and keeps its dtype.

**GPRPy** reads field files, plots them, and applies the usual processing chain (dewow, gain, background removal, migration). Here it is the reference implementation, not the code under test. `src/02c_gprpy_reference.py` runs GPRPy's dewow (32 samples, 25 ns) and AGC (64 samples, 50 ns) on the Dinner Point Avenue profile and saves the arrays. `src/03b_compare_gprpy.py` repeats those two steps with this repository's functions. The windows are not identical: GPRPy's interior window is one sample longer and centred on the sample, and its AGC divides by the L2 norm of the window rather than by the RMS. Dewow still agrees. AGC agrees in shape and differs by a nearly constant scale of about √64.

## Processing steps and their order

The processing order in `src/02b_preprocessing.py` is:

1. **Time zero.** Find the first break on each trace and shift it to sample 0. Later times then share an origin. This is alignment, not a filter.
2. **Dewow.** Subtract a running mean along time. Antenna coupling and induction add a slow bias, well below the pulse frequency. The window has to be longer than the pulse and shorter than the record, so the reflection stays and the bias goes.
3. **Background removal.** Subtract the mean trace. The direct wave and system ringing arrive at nearly the same time on every trace, so they form a horizontal band. A pipe changes from trace to trace and remains. On a short profile the hyperbola itself is in the mean, and subtracting it leaves an artefact near the apex.
4. **Band-pass.** Keep about half to twice the antenna frequency. Energy below that is leftover wow. Energy above it is noise. Zero phase keeps the arrival time.
5. **Gain.** Multiply by a power of travel time (`gain_tpow`), or divide by a running RMS (`gain_agc`). Spreading and absorption make a deep reflection weaker. Gain restores its visibility. It also raises whatever noise is left in the quiet part of the trace. A small constant (1e-8) keeps a silent sample from being divided by zero.

Steps 2–4 are the denoise. Step 5 is display. Migration is not in this chain; it comes after detection (below).

**Why the order matters.** Two steps are fixed by what they do to each trace. Time zero comes first: it shifts each trace by its own amount, and the mean trace only cancels the direct wave once those arrivals line up. Gain comes last: AGC scales each trace by its own running RMS, so after it the direct wave no longer has the same amplitude on every trace and the mean trace no longer cancels it, and any gain applied before the band-pass would boost the noise the filter is meant to remove. Dewow, background removal and band-pass are all linear and act along different axes, so between themselves their order changes little beyond the record edges; the order above is the usual one.

`run_chain` in `src/02b_preprocessing.py` runs any subset of these steps, always in this order, with the windows of the web samples: dewow and AGC over three centre periods, a band from half to twice the centre frequency. With every step on it reproduces the chain used for the training crops and the web samples (`src/05a_render_synthetic.py`, `src/07a_export_demo_samples.py`) bit for bit; a test checks that on the sample scene. For an image (`kind="image"`) time zero never runs, because an image has no first break.

**AGC or SEC.** Both are the last step and both make deep reflections visible, in different ways.

- **AGC** (automatic gain control) divides each sample by the RMS of a short window around it. Every part of every trace ends up at a similar level. That is easy to look at and is what the detector was trained on, but it removes true relative amplitudes: a strong and a weak reflector look alike, and so do a metal pipe and a plastic one.
- **SEC** (spreading and exponential compensation, `gain_sec`) multiplies every trace by the same curve, g(t) = (t / t_ref)^p · exp(α · v · t), capped at a maximum gain and 1 before t_ref (one centre period). The power p undoes geometric spreading, and α (in nepers per metre, dB/m ÷ 8.686) undoes absorption along the two-way path. Relative amplitudes between traces and between reflectors are kept, so polarity and strength can still be compared.

The detector was trained on AGC-style images, so AGC matches its training; since GPRadar-API 2.2.0 and GPRadar-UI 1.3.0 the default is SEC, which keeps relative amplitudes between traces but was compared with AGC on 2 simulated scans only. Choose SEC when amplitude matters: comparing reflectors, reading polarity, or mapping attenuation. To pick α, start from the low-loss attenuation of the soil, **α ≈ 1.69 · σ / √εr** in dB/m with σ in mS/m (`attenuation_db_m_from_soil`), the same rule as the absorption formula in [gpr_basics.md](gpr_basics.md), and adjust until the deep part of the record neither fades nor grows.

How much the detector loses on SEC images is measured by `python src/09b_validate_circle_fit.py run --gain-compare --levels none`, which runs the detector on the field scenes with AGC and with SEC (default α, and α from each scene's soil) and writes recall, false boxes per scan and the median circle top-depth error per gain to `results/gain_comparison.csv`. On the committed sample scene (one target) all three gains found the target, and SEC removed the one false box AGC drew, with a top-depth error of 1.2 mm for AGC, 2.7 mm for SEC with the default α and 6.1 mm with α from the soil; on the full simulation set (not committed; two scenes, three targets) SEC with α from the soil missed one of the three targets, so the detector does not lose much on SEC at the default α, but one scene is too few to rank the gains. See the lesson learned in [index.html](index.html) and the limitations in [MODEL_CARD.md](MODEL_CARD.md).

![AGC against SEC](figures/gain_agc_vs_sec.png)

`src/03c_plot_gain_comparison.py` draws the two gains side by side on the 1.5 GHz pipe and on the committed 400 MHz field scene, with the RMS over traces against time. AGC makes every part of the record about equally strong: on the pipe the quiet tail after the reflection becomes bands as strong as the reflection's flanks, and on the field scene the layer and rock reflections and the late ringing reach the level of the target. With SEC the target stays the strongest event. The ratio of late to early RMS, a crude measure of how much the late record is lifted, is 0.59 (AGC) against 0.06 (SEC) on the pipe and 1.05 against 0.89 on the field scene. The detector learned the left-hand look. The processing figures in [index.html](index.html) (Figures 2 and 3) are now drawn with SEC, as the web app shows them, while the training crops (`src/05a_render_synthetic.py`) and the detector stay on AGC.

## Migration after detection

Migration moves each reflection back to the place it came from, so a hyperbola collapses to a compact spot at the target's top. It runs after detection, on the same processed record. The detector is trained on hyperbolas, the shape an unmigrated record shows, so migrated data is never fed to it.

`stolt_migrate` in `src/09c_migration.py` is constant-velocity F-K (Stolt) migration. It treats the record as the wavefield of sources on the reflectors that all fire at t = 0 and travel at v / 2 (the exploding reflector). A 2D Fourier transform takes the record to frequency ω and horizontal wavenumber kx; each point is moved to its vertical wavenumber kz through ω = (v / 2) · √(kx² + kz²), scaled by the Jacobian, and transformed back. Output time is 2z / v, so depth is v · t / 2. The record is zero-padded and its edges tapered so that events do not wrap around. `kirchhoff_migrate`, a slow diffraction sum, is kept to cross-check it.

**Reading the velocity.** With the right velocity the hyperbola closes onto the target's top. Too slow a velocity leaves it partly open, an arch with its arms still down (under-migrated). Too fast a velocity overshoots into an upward "smile" (over-migrated). `make migration` migrates each simulated target at 0.8, 1.0 and 1.2 times the effective velocity and writes `results/migration_validation.csv` and `figures/migration_check.png`; on the committed data (9 targets) the median focus lies 2.5 mm from the true top at the true velocity, against 10.1 mm at 0.8 v and 4.5 mm at 1.2 v (6.6, 12.8 and 4.8 mm on the full simulation set, not committed, 11 targets). Distance alone is therefore a weak test: depth is v · t / 2 at the velocity used, and a large target (a 20 cm void) focuses more tightly a little above its true velocity, because its reflection is the hyperbola of its centre. The shape of the image (open, closed, smile) is the check; the focus brightness only drops reliably for small targets.

**Assumptions.** Zero offset: transmitter and receiver are treated as one point, so the antenna offset is ignored; that is small for targets much deeper than the offset and not for the 4 cm pipe-study offset over 5 to 9 cm depths. Constant velocity: one velocity for the whole section. On layered soil use the time-average velocity down to the depth of interest; reflectors above and below it are focused with the wrong velocity.

## Files

- `src/02b_preprocessing.py`: the processing steps, `run_chain`, `gain_sec` and `attenuation_db_m_from_soil`.
- `src/02c_gprpy_reference.py` and `src/03b_compare_gprpy.py`: the GPRPy reference and the comparison.
- `src/03a_plot_preprocessing.py`: figures of each step and of the spectrum.
- `src/09c_migration.py`: Stolt and Kirchhoff migration, the depth axis and focus points.
- `test/02b_test_preprocessing.py` and `test/09c_test_migration.py`: their tests.
