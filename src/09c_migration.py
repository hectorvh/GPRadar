"""Constant-velocity migration: collapse each hyperbola to a spot at its target.

Migration moves every reflection back to the place it came from. With the
right velocity a hyperbola becomes a compact spot at the target's top; too
slow a velocity leaves it partly open (under-migrated), too fast turns it into
an upward "smile" (over-migrated). That makes migration a visual check of the
eps_r used for the circle fit.

It runs AFTER detection, on the same processed record. The detector is trained
on hyperbolas, so migrated data is never fed to it.

Assumptions, both strong on field data:

- Zero offset. The section is treated as if transmitter and receiver sat at
  the same point (the exploding-reflector model). The Tx-Rx offset is ignored;
  at 0.16 m over targets deeper than about 0.5 m the error is small.
- Constant velocity. One velocity for the whole section. On layered soil, use
  the time-average velocity down to the depth of interest; reflectors above
  and below it are focused with the wrong velocity.

Time axes are two-way time in ns; output time is 2 z / v, so depth is v t / 2.
NumPy and SciPy only.
"""

import importlib
import sys
from pathlib import Path

import numpy as np
from scipy.signal import hilbert

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _next_pow2(value):
    return 1 << int(np.ceil(np.log2(max(int(value), 1))))


def _cosine_ramp(n, fraction):
    """Ramp from 0 to 1 over ``fraction`` of n samples (half a cosine)."""

    width = int(round(float(fraction) * n))
    if width < 1:
        return np.ones(0)
    return 0.5 - 0.5 * np.cos(np.pi * (np.arange(width) + 0.5) / width)


def stolt_migrate(
    data, dt_ns, trace_spacing_m, velocity_m_ns, pad_traces=None, pad_samples=None, taper=0.1
):
    """F-K (Stolt) migration of a zero-offset section at one velocity.

    Exploding reflector: the section is the wavefield of sources on the
    reflectors firing at t = 0 and travelling at v / 2, so the two-way
    hyperbola becomes a one-way problem at half the velocity.

    Steps: cosine taper over ``taper`` of the traces at both ends and of the
    samples at the bottom (the top is the real start of the record, and is
    left alone); zero-pad in time and space (default: the next power of two
    of twice each size) so the FFT does not wrap events around; 2D FFT to
    (omega, kx); zero the evanescent region |kx| > |omega| / (v / 2); map each
    output vertical frequency to omega = sign(kz) * (v / 2) * sqrt(kx**2 + kz**2)
    by linear interpolation along omega; scale by the Jacobian; inverse FFT.

    The Jacobian (v / 2)**2 * kz / omega is applied on the output time axis,
    where kz = omega_out / (v / 2), so it reads omega_out / omega; the
    remaining v / 2 is the change of variable from kz to omega_out. It is set
    to 0 where omega = 0 (only at kx = kz = 0, the mean).

    Returns the migrated section on the input time axis (output time = 2 z / v),
    cropped to the input size.
    """

    values = np.asarray(data, dtype=np.float64)
    if values.ndim != 2 or values.size == 0:
        raise ValueError("data must have shape (samples, traces)")
    dt_ns, dx, v = float(dt_ns), float(trace_spacing_m), float(velocity_m_ns)
    if dt_ns <= 0 or dx <= 0 or v <= 0:
        raise ValueError("dt_ns, trace_spacing_m and velocity_m_ns must be positive")
    if not 0 <= taper < 0.5:
        raise ValueError("taper must be in [0, 0.5)")
    n_samples, n_traces = values.shape
    nt = int(pad_samples) if pad_samples else _next_pow2(2 * n_samples)
    nx = int(pad_traces) if pad_traces else _next_pow2(2 * n_traces)
    if nt < n_samples or nx < n_traces:
        raise ValueError("padding must not be smaller than the data")

    tapered = values.copy()
    ramp = _cosine_ramp(n_traces, taper)
    if ramp.size:
        tapered[:, : ramp.size] *= ramp
        tapered[:, n_traces - ramp.size :] *= ramp[::-1]
    ramp = _cosine_ramp(n_samples, taper)
    if ramp.size:
        tapered[n_samples - ramp.size :, :] *= ramp[::-1, np.newaxis]

    padded = np.zeros((nt, nx))
    padded[:n_samples, :n_traces] = tapered
    spectrum = np.fft.fft2(padded)
    omega = 2.0 * np.pi * np.fft.fftfreq(nt, d=dt_ns)  # rad/ns
    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)  # rad/m
    v_half = 0.5 * v

    # Evanescent energy cannot come from a real reflector.
    spectrum[np.abs(kx)[np.newaxis, :] * v_half > np.abs(omega)[:, np.newaxis]] = 0.0

    order = np.argsort(omega)
    omega_sorted = omega[order]
    migrated = np.zeros_like(spectrum)
    omega_out = omega  # output vertical frequency, = (v / 2) kz
    for column in range(nx):
        target = np.sign(omega_out) * np.sqrt(omega_out**2 + (v_half * kx[column]) ** 2)
        trace = spectrum[order, column]
        real = np.interp(target, omega_sorted, trace.real, left=0.0, right=0.0)
        imag = np.interp(target, omega_sorted, trace.imag, left=0.0, right=0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            jacobian = np.where(target != 0.0, omega_out / target, 0.0)
        migrated[:, column] = (real + 1j * imag) * jacobian
    image = np.fft.ifft2(migrated).real
    return image[:n_samples, :n_traces]


def kirchhoff_migrate(data, dt_ns, trace_spacing_m, velocity_m_ns, aperture_m=None):
    """Diffraction summation: a slow reference to cross-check Stolt.

    Each output point (x, t0) sums the input along the hyperbola
    t = sqrt(t0**2 + (2 (x' - x) / v)**2) over traces within ``aperture_m``,
    weighted by the obliquity t0 / t and interpolated linearly in time. No
    wavelet-shaping filter, so amplitudes are only roughly comparable with
    Stolt; focus positions are. Only for tests and small records.
    """

    values = np.asarray(data, dtype=np.float64)
    if values.ndim != 2 or values.size == 0:
        raise ValueError("data must have shape (samples, traces)")
    dt_ns, dx, v = float(dt_ns), float(trace_spacing_m), float(velocity_m_ns)
    n_samples, n_traces = values.shape
    t0 = np.arange(n_samples) * dt_ns
    x = np.arange(n_traces) * dx
    aperture = np.inf if aperture_m is None else float(aperture_m)
    out = np.zeros_like(values)
    for out_trace in range(n_traces):
        for in_trace in range(n_traces):
            distance = x[in_trace] - x[out_trace]
            if abs(distance) > aperture:
                continue
            t = np.sqrt(t0**2 + (2.0 * distance / v) ** 2)
            sample = t / dt_ns
            inside = sample <= n_samples - 1
            low = np.floor(sample[inside]).astype(int)
            high = np.minimum(low + 1, n_samples - 1)
            frac = sample[inside] - low
            column = values[:, in_trace]
            picked = (1.0 - frac) * column[low] + frac * column[high]
            with np.errstate(divide="ignore", invalid="ignore"):
                weight = np.where(t[inside] > 0, t0[inside] / t[inside], 1.0)
            out[inside, out_trace] += weight * picked
    return out


def time_to_depth_axis(n_samples, dt_ns, velocity_m_ns):
    """Depth in metres of each sample of a migrated section: z = v t / 2."""

    return 0.5 * float(velocity_m_ns) * np.arange(int(n_samples)) * float(dt_ns)


def migrate_record(
    raw_or_processed,
    dt_ns,
    trace_spacing_m,
    velocity_m_ns,
    frequency_mhz,
    steps=("time_zero", "dewow", "background", "bandpass", "gain"),
    kind="raw",
    gain_method="agc",
    **gain_options,
):
    """Process, migrate, then gain: returns (migrated, depth_m).

    The enabled steps up to and including band-pass run first (02b
    ``run_chain``), then Stolt migration, then the chosen gain (AGC or SEC,
    with the chain's parameters) if "gain" is in ``steps``. Gain comes last
    because AGC would otherwise reshape the hyperbola's amplitudes before
    they are summed. Depth is measured from the record's time zero.
    """

    processing = importlib.import_module("02b_preprocessing")
    dt_s = float(dt_ns) * 1e-9
    frequency_hz = float(frequency_mhz) * 1e6
    before_gain = tuple(step for step in steps if step != "gain")
    processed, _info = processing.run_chain(
        raw_or_processed, dt_s, frequency_hz, steps=before_gain, kind=kind
    )
    migrated = stolt_migrate(processed, dt_ns, trace_spacing_m, velocity_m_ns)
    if "gain" in steps:
        # SEC needs a velocity; the migration velocity unless told otherwise.
        options = dict(gain_options)
        gain_velocity = options.pop("gain_velocity_m_ns", velocity_m_ns)
        migrated, _gain_info = processing.run_chain(
            migrated, dt_s, frequency_hz, steps=("gain",), kind="image",
            gain_method=gain_method, velocity_m_ns=gain_velocity, **options,
        )
    return migrated, time_to_depth_axis(migrated.shape[0], dt_ns, velocity_m_ns)


def focus_points(migrated, dt_ns, trace_spacing_m, velocity_m_ns, boxes):
    """Where each box's energy ended up after migration.

    ``boxes`` are (x_min, y_min, x_max, y_max) in trace and sample indices of
    the section before migration. Migration keeps the apex time and pulls the
    flanks into it, so the same x range and the box's own time range (top to
    bottom) hold the focus. Returns one dict per box: x_m (from the first
    trace), depth_m = v t / 2, time_ns and the envelope amplitude at the
    maximum, refined in time with a 3-point parabola.
    """

    envelope = np.abs(hilbert(np.asarray(migrated, dtype=np.float64), axis=0))
    n_samples, n_traces = envelope.shape
    out = []
    for box in boxes:
        x_min, y_min, x_max, y_max = (float(v) for v in box)
        first = max(int(np.ceil(x_min - 0.5)), 0)
        last = min(int(np.floor(x_max - 0.5)), n_traces - 1)
        top = max(int(np.ceil(y_min)), 0)
        bottom = min(int(np.floor(y_max)), n_samples - 1)
        if last < first or bottom < top:
            out.append({"x_m": np.nan, "depth_m": np.nan, "time_ns": np.nan, "amplitude": np.nan})
            continue
        region = envelope[top : bottom + 1, first : last + 1]
        row, col = np.unravel_index(int(np.argmax(region)), region.shape)
        sample, trace = top + row, first + col
        shift = 0.0
        if 0 < sample < n_samples - 1:
            a, b, c = envelope[sample - 1 : sample + 2, trace]
            curvature = a - 2.0 * b + c
            if curvature < 0:
                shift = float(np.clip(0.5 * (a - c) / curvature, -0.5, 0.5))
        time_ns = (sample + shift) * float(dt_ns)
        out.append(
            {
                "x_m": trace * float(trace_spacing_m),
                "depth_m": 0.5 * float(velocity_m_ns) * time_ns,
                "time_ns": time_ns,
                "amplitude": float(envelope[sample, trace]),
            }
        )
    return out
