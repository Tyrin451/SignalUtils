from signalutils.signals import TimeSignal
from signalutils.utils.utils import butter_lowpass_filter

import numpy as np

def sinewave(amplitude : float = 1.0, frequency : float = 10 , dt : float = 0.001, n : int = 1024, **kwargs) -> TimeSignal:
    """
    Génération d'un signal sinus

    Parameters
    ----------
    amplitude : float, optional
        Amplitude, by default 1.0
    frequency : float, optional
        Fréquence, by default 10
    dt : float, optional
        Pas de temps, by default 0.001
    n : int, optional
        Nombre de point, by default 1024

    Returns
    -------
    TimeSignal
        Signal temporel sinusoidale.
    """
    fs = 1/dt
    t = np.arange(n)/fs
    signal = 0.5*amplitude*np.sin(2*np.pi*frequency*t)
    return TimeSignal(t,signal)

def halfsine(amplitude : float = 1.0, T : float = 10e-3, 
    dt : float = 0.001, n : int = 1024, **kwargs) -> TimeSignal:
    """
    Génération d'un signal demi-sinus

    Parameters
    ----------
    amplitude : float, optional
        Amplitude max du signal, by default 1.0
    T : float, optional
        Durée du demi-sinus, by default 10e-3
    dt : float, optional
        Pas de temps, by default 0.001
    n : int, optional
        Nombre de point, by default 1024

    Returns
    -------
    TimeSignal
        Signal temporel demi-sinus.
    """
    fs = 1/dt
    t = np.arange(n)/fs
    omega = 2*np.pi/(2*T)
    index_signal = np.where(t<T)
    signal = np.zeros(len(t))
    signal[index_signal] = amplitude*np.sin(omega*t[index_signal])
    return TimeSignal(t,signal)
    
def sawtooth(amplitude : float = 1.0, T : float = 10e-3, 
    dt : float = 0.001, n : int = 1024, **kwargs) -> TimeSignal:
    """
    Génération d'un signal dent de scie

    Parameters
    ----------
    amplitude : float, optional
        Amplitude, by default 1.0
    T : float, optional
        Durée de la dent de scie, by default 10e-3
    dt : float, optional
        Pas de temps, by default 0.001
    n : int, optional
        Nombre de point, by default 1024

    Returns
    -------
    TimeSignal
        Signal dent de scie.
    """
    fs = 1/dt
    t = np.arange(n)/fs
    index_signal = np.where(t<=T)
    signal = np.zeros(len(t))
    signal[index_signal] = amplitude*(1/T)*t[index_signal]
    return TimeSignal(t,signal)

def random_signal(amplitude : float = 1.0, s : float = 1, freq_filtre : float = 2000,
    dt : float = 0.001, n : int = 1024, **kwargs) -> TimeSignal:
    
    fs = 1/dt
    t = np.arange(n)/fs
    #signal aléatoire
    raw_signal = TimeSignal(t, amplitude*np.random.normal(0,s,n))
    #filtre passe bas
    input_signal = TimeSignal(t, butter_lowpass_filter(raw_signal.y, freq_filtre, fs))
    return input_signal
    
    