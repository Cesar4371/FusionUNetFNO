import numpy as np


# ============================================================
# COLORED NOISE
# ============================================================
def add_colored_noise(trace, rng, snr_range=(10, 20)):
    """
    Adds zero-mean 1/f noise over time with a random SNR. Each channel gets
    independent noise.

    Parameters
    ----------
    trace : np.ndarray
        Waveform with shape (time, channels).
    rng : np.random.Generator
        Generator used for every random draw.
    snr_range : tuple of float, optional
        Range of the SNR in dB, drawn uniformly. Default is (10, 20).

    Returns
    -------
    np.ndarray
        Waveform with the added noise.
    """
    snr_db = rng.uniform(*snr_range)
    N = trace.shape[0]
    freqs = np.fft.rfftfreq(N)
    freqs[0] = 1.0  # avoids dividing by 0; this bin is removed below

    noise = rng.standard_normal(trace.shape)
    noise_fft = np.fft.rfft(noise, axis=0)
    noise_fft /= np.sqrt(freqs)[:, None]
    noise_fft[0] = 0  # no 0 Hz term, so the SNR is not spent on an offset
    noise = np.fft.irfft(noise_fft, n=N, axis=0)

    signal_power = np.mean(trace**2)
    noise_power = np.mean(noise**2)

    scale = np.sqrt(signal_power / (10**(snr_db/10)) / noise_power)
    noise *= scale

    return trace + noise


# ============================================================
# LABELS
# ============================================================
def label_reach(sigma):
    """
    Distance beyond which a pick's Gaussian is below 1e-6 of its peak
    (5.3 sigma).

    Parameters
    ----------
    sigma : float
        Standard deviation of the Gaussian label, in samples.

    Returns
    -------
    int
        Distance in samples.
    """
    return int(np.ceil(np.sqrt(2 * np.log(1e6)) * sigma))


def gaussian_at(length, center, vector_label, sigma=10):
    """
    Gaussian label centred on `center`, for any value of `center` (also 0 or
    outside the window).

    Parameters
    ----------
    length : int
        Window length (unused; kept for the same signature as gaussian_label).
    center : float
        Pick position in samples.
    vector_label : np.ndarray
        Sample positions of the window, np.arange(length).
    sigma : float, optional
        Standard deviation in samples. Default is 10.

    Returns
    -------
    np.ndarray
        Gaussian label with the shape of `vector_label`.
    """
    return np.exp(-0.5 * ((vector_label - center) / sigma) ** 2)


def gaussian_label(
        length,
        center,
        vector_label,
        sigma=10
    ):
    """
    Gaussian label centred on `center`. A center of 0 or below gets no label.

    Old rule, kept for the multiples (-1 = no pick) and for edge_labels=False;
    training uses gaussian_at instead (2026-11-21).

    Parameters
    ----------
    length : int
        Window length.
    center : float
        Pick position in samples; 0 or below means no pick.
    vector_label : np.ndarray
        Sample positions of the window, np.arange(length).
    sigma : float, optional
        Standard deviation in samples. Default is 10.

    Returns
    -------
    np.ndarray
        Gaussian label, or a zero when there is no pick.
    """
    if center > 0:
        return np.exp(-0.5 * ((vector_label - center) / sigma) ** 2)
    else:
        return np.zeros_like(length)


# ============================================================
# MULTIPLE ARRIVALS
# ============================================================
def add_multiple_arrivals(
        trace,
        p_sample,
        s_sample,
        fs,
        rng,
        max_multiples=1,
        delay_range=(12.0, 20.0),
        p_only_prob=0.5,
        min_shift=200,
        p_only_len=(300, 1500)
    ):
    """
    Adds delayed copies of the arrivals to the trace.

    Each copy is built from the original trace, so copies never include
    earlier copies. A P-only copy needs both picks, because the copied
    segment starts at P and stops before S. No copy is added if it cannot fit.

    Parameters
    ----------
    trace : np.ndarray
        Waveform with shape (time, channels).
    p_sample : float
        P pick in samples (-1 if missing).
    s_sample : float
        S pick in samples (-1 if missing).
    fs : float
        Sampling rate [Hz].
    rng : np.random.Generator
        Generator used for every random draw.
    max_multiples : int, optional
        Largest number of copies. Default is 1.
    delay_range : tuple of float, optional
        Range of the delay of a full copy, in seconds. Default is (12.0, 20.0).
    p_only_prob : float, optional
        Probability of a P-only copy. Default is 0.5.
    min_shift : int, optional
        Smallest delay in samples. Default is 200.
    p_only_len : tuple of int, optional
        Minimum and maximum length of a P-only copy, in samples.
        Default is (300, 1500).

    Returns
    -------
    tuple
        The new trace and an array of [new_p, new_s] per copy
        (-1 means no label).
    """
    original = trace.copy()
    trace = trace.copy()
    n_multiples = rng.integers(1, max_multiples + 1)
    multiples = np.empty( [n_multiples,2] )

    for i in range(n_multiples):
        if 0 <= p_sample < s_sample and rng.random() < p_only_prob:
            arrival, new_p, new_s = shift_p_wave_only(
                original,
                p_sample,
                s_sample,
                rng,
                min_shift,
                p_only_len
            )
        else:
            arrival, new_p, new_s = shift_right_only(
                original,
                p_sample,
                s_sample,
                fs,
                delay_range,
                rng,
                min_shift
            )

        multiples[i] = [new_p, new_s]
        trace += arrival

    return trace, multiples


def shift_right_only(
        trace,
        p_sample,
        s_sample,
        fs,
        delay_range,
        rng,
        min_shift=200
    ):
    """
    Delayed copy of the whole trace. A missing pick (< 0) stays missing.
    Picks can be fractional, and the new picks keep the fraction.

    Parameters
    ----------
    trace : np.ndarray
        Waveform with shape (time, channels).
    p_sample : float
        P pick in samples (-1 if missing).
    s_sample : float
        S pick in samples (-1 if missing).
    fs : float
        Sampling rate [Hz].
    delay_range : tuple of float
        Range of the delay, in seconds.
    rng : np.random.Generator
        Generator used for every random draw.
    min_shift : int, optional
        Smallest delay in samples. Default is 200.

    Returns
    -------
    tuple
        (arrival, new_p, new_s). arrival is only the copy, with the shape of
        trace, and is all zeros when no copy fits (new_p = new_s = -1).
    """
    arrival = np.zeros_like(trace)
    if p_sample < 0 and s_sample < 0:
        return arrival, -1, -1

    n_samples = int(trace.shape[0])

    # Keep the copy inside the trace
    delay = int(rng.uniform(*delay_range) * fs)
    max_shift = min(delay, int(n_samples - 1 - max(p_sample, s_sample)))
    if max_shift < min_shift:
        return arrival, -1, -1
    shift = rng.integers(max(min_shift, max_shift//2), max_shift + 1)

    new_p = p_sample + shift if p_sample >= 0 else -1
    new_s = s_sample + shift if s_sample >= 0 else -1
    arrival[shift:] = trace[:n_samples - shift]

    return arrival, new_p, new_s


def shift_p_wave_only(
        trace,
        p_sample,
        s_sample,
        rng,
        min_shift=200,
        p_only_len=(300, 1500)
    ):
    """
    Copy of the P wave pasted at the end of the window, so it runs off the
    limit instead of stopping abruptly.

    Its length is drawn from p_only_len, so its position varies: with 6000
    samples and (300, 1500) it starts between 4500 and 5700. If S comes
    sooner, the copy stops before S and starts later, so it has no S energy
    and no S label. The copy starts at least min_shift samples after the
    original S; it is shortened to fit, and not added if it would be shorter
    than the minimum. Picks can be fractional, and new_p keeps the fraction.

    Parameters
    ----------
    trace : np.ndarray
        Waveform with shape (time, channels).
    p_sample : float
        P pick in samples.
    s_sample : float
        S pick in samples.
    rng : np.random.Generator
        Generator used for every random draw.
    min_shift : int, optional
        Smallest gap between the original S and the copy, in samples.
        Default is 200.
    p_only_len : tuple of int, optional
        Minimum and maximum length of the copy, in samples.
        Default is (300, 1500).

    Returns
    -------
    tuple
        (arrival, new_p, -1). arrival is only the copy, with the shape of
        trace, and is all zeros when no copy fits (new_p = -1).
    """
    arrival = np.zeros_like(trace)
    if not (0 <= p_sample < s_sample):
        return arrival, -1, -1

    p_start = int(p_sample)
    s_start = int(s_sample)
    n_samples = trace.shape[0]

    min_len, max_len = p_only_len
    p_wave = s_start - p_start
    room = n_samples - s_start - min_shift
    length = min(int(rng.integers(min_len, max_len + 1)), p_wave, room)
    if length < 1 or length < min(min_len, p_wave):
        return arrival, -1, -1

    start = n_samples - length
    arrival[start:] = trace[p_start:p_start + length]

    return arrival, p_sample + (start - p_start), -1


# ============================================================
# RANDOM SHIFT
# ============================================================
def random_shift(
        trace,
        p_picks,
        s_picks,
        rng,
        max_shift=4500,
        min_after=500,
        block=200,
        return_shift=False
    ):
    """
    Moves the whole window right by k samples, k uniform in [1, k_max], so the
    first arrival lands later in the window.

    Added 2026-11-20: STEAD, 75 % of training, has P at 12-2877 samples
    (median 699), and the whole-window models missed INSTANCE P at ~1900.
    k_max = min(max_shift, N - 1 - min_after - first pick), so the first P
    (or S when there is no P) stays min_after samples before the window end;
    later picks that leave the window are dropped. The first k samples are
    filled with 1/f noise, per channel with the mean and std of the
    pre-arrival noise (trace[:first - 50]; if that is shorter than `block`,
    the quietest `block`-sample piece of the trace).

    Parameters
    ----------
    trace : np.ndarray
        Waveform with shape (time, channels).
    p_picks : list of float
        P picks in samples.
    s_picks : list of float
        S picks in samples.
    rng : np.random.Generator
        Generator used for every random draw.
    max_shift : int, optional
        Largest shift in samples. Default is 4500.
    min_after : int, optional
        Samples kept between the first pick and the window end. Default is 500.
    block : int, optional
        Length of the noise piece used when the pre-arrival part is too short.
        Default is 200.
    return_shift : bool, optional
        Whether to also return k (0 when unchanged; used for the edge labels,
        2026-11-21). Default is False.

    Returns
    -------
    tuple
        (trace, p_picks, s_picks), plus k if return_shift. Unchanged when
        there is no pick or no room (k_max < 1).
    """
    N = trace.shape[0]
    firsts = p_picks if len(p_picks) else s_picks
    if not len(firsts):
        return (trace, p_picks, s_picks, 0) if return_shift else (trace, p_picks, s_picks)

    first = int(min(firsts))
    k_max = min(int(max_shift), N - 1 - int(min_after) - first)
    if k_max < 1:
        return (trace, p_picks, s_picks, 0) if return_shift else (trace, p_picks, s_picks)
    k = int(rng.integers(1, k_max + 1))

    # Noise statistics from the pre-arrival part, or the quietest block
    pre = trace[:max(first - 50, 0)]
    if pre.shape[0] < block:
        n_blk = N // block
        blocks = trace[:n_blk * block].reshape(n_blk, block, -1)
        pre = blocks[int(np.argmin((blocks ** 2).mean(axis=(1, 2))))]

    # 1/f noise with unit std, then the pre-arrival mean and std
    noise = rng.standard_normal((k, trace.shape[1]))
    if k > 1:
        freqs = np.fft.rfftfreq(k)
        freqs[0] = 1.0
        f = np.fft.rfft(noise, axis=0) / np.sqrt(freqs)[:, None]
        f[0] = 0
        noise = np.fft.irfft(f, n=k, axis=0)
        noise /= noise.std(axis=0, keepdims=True) + 1e-12
    noise = noise * pre.std(axis=0, keepdims=True) + pre.mean(axis=0, keepdims=True)

    out = np.concatenate([noise.astype(trace.dtype), trace[:N - k]], axis=0)
    p_new = [p + k for p in p_picks if p + k < N]
    s_new = [s + k for s in s_picks if s + k < N]

    return (out, p_new, s_new, k) if return_shift else (out, p_new, s_new)


# ============================================================
# POISON TRACES
# ============================================================
def poisoning(trace, rng):
    """
    Replaces one or two channels with noise or zeros.

    Cases (probability):
        2: one channel replaced by noise (0.30)
        3: two channels replaced by noise (0.20)
        4: one channel set to zero (0.30)
        5: two channels set to zero (0.20)

    The channels are drawn at random from all of them, and at most two are
    changed, so at least one always stays intact.

    Parameters
    ----------
    trace : np.ndarray
        Waveform with shape (time, channels); changed in place.
    rng : np.random.Generator
        Generator used for every random draw.

    Returns
    -------
    np.ndarray
        The changed waveform.
    """
    aug = rng.choice(
        np.arange(2, 6),
        p=[0.30, 0.20, 0.30, 0.20]
    )

    n_poisoned = 1 if aug in (2, 4) else 2
    channels = rng.choice(trace.shape[1], size=n_poisoned, replace=False)

    for channel in channels:
        # Cases 2 and 3: channels replaced by noise
        if aug in (2, 3):
            std = np.std(trace[:, channel])

            if not np.isfinite(std) or std < 1e-8:
                std = 1e-8

            trace[:, channel] = (
                std * rng.standard_normal(trace.shape[0]) )

        # Cases 4 and 5: channels set to zero
        else:
            trace[:, channel] = 0

    return trace


# ============================================================
# EPICENTRAL DISTANCE
# ============================================================
def ep_distance(df, coords):
    """
    Great-circle (haversine) distance between event and station.

    Parameters
    ----------
    df : pandas.DataFrame
        Metadata table.
    coords : list of str
        Column names of the event latitude, event longitude, station latitude
        and station longitude, in degrees.

    Returns
    -------
    np.ndarray
        Epicentral distance in km.
    """
    R = 6371.0  # km

    lat_event = df[coords[0]].to_numpy()
    lon_event = df[coords[1]].to_numpy()
    lat_sta = df[coords[2]].to_numpy()
    lon_sta = df[coords[3]].to_numpy()

    lat1 = np.radians(lat_event)
    lat2 = np.radians(lat_sta)

    dlat = np.radians(lat_sta - lat_event)
    dlon = np.radians(lon_sta - lon_event)

    a = (
        np.sin(dlat / 2)**2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2)**2
    )

    c = 2 * np.arcsin(np.sqrt(a))

    return R * c
