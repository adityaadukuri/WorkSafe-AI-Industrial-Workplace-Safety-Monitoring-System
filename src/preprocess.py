from scipy.signal import butter, filtfilt

def butter_lowpass_filter(data, cutoff=20, fs=50, order=4):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype="low")
    return filtfilt(b, a, data, axis=0)
