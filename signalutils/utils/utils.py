import numpy as np
from math import log, exp, sqrt
from typing import Any
from scipy.signal import butter, lfilter, freqz
import logging

logger = logging.getLogger(__name__)

def linlin_rms(x : np.ndarray, y : np.ndarray) -> float:
    """
    Retour la valeur RMS par une interpolation lin-lin

    Parameters
    ----------
    x : np.ndarray
        fréquence
    y : np.ndarray
        valeur du signal

    Returns
    -------
    float
        Valeur RMS calculée
    """
    return sqrt(np.trapz(y, x))

def loglog_rms(x : np.ndarray, y : np.ndarray) -> float:
    """
    Retour la valeur RMS par une interpolation log-log

    Parameters
    ----------
    x : np.ndarray
        fréquence
    y : np.ndarray
        valeur du signal

    Returns
    -------
    float
        Valeur RMS calculée
    """
    s = np.zeros([len(x)-1])
    for i,_ in enumerate(x[:-1]):
        b = log(y[i+1]/y[i])/log(x[i+1]/x[i])
        if b == -1:
            s[i] = x[i]*y[i]*log(x[i+1]/x[i])
        else:
            s[i] = (x[i+1]*y[i+1]-x[i]*y[i])/(b+1)
    return sqrt(np.sum(s))

def butter_lowpass(cutoff : float, fs : float, order : int = 5) -> Any:
    """
    Détermine les coefficients d'un filtre passe-bas de Butterworth.
    https://stackoverflow.com/questions/25191620/creating-lowpass-filter-in-scipy-understanding-methods-and-units

    Parameters
    ----------
    cutoff : float
        Fréquence coupure
    fs : float
        Fréquence d'échantillonnage
    order : int, optional
        Ordre du filtre, by default 5

    Returns
    -------
    Any
        Coefficient du filtre passe-bas de Butterworth.
    """
    b, a = butter(order, cutoff, fs=fs, btype='low', analog=False)
    return b, a

def butter_lowpass_filter(data : np.ndarray, cutoff : float, fs : float, order : int =5) -> np.ndarray:
    """
    Retourne la valeur du signal filtré par le filtre passe-bas

    Parameters
    ----------
    data : np.ndarray
        Signal
    cutoff : float
        Fréquence coupure
    fs : float
        Fréquence d'échantillonnage
    order : int, optional
        Ordre du filtre, by default 5

    Returns
    -------
    np.ndarray
        Signal filtré
    """
    b, a = butter_lowpass(cutoff, fs, order=order)
    y = lfilter(b, a, data)
    return y
    
def peak_crest(n0p : float, T : float, alpha : float = 0.5) -> float:
    """
    Calcul du facteur de pic (ratio pic/valeur rms)

    Parameters
    ----------
    n0p : float
        Fréquence centrale (nombre de passage à zeros moyen par seconde)
    T : float
        Durée du signal
    alpha : float, optional
        Probabilité d'apparition du pic maximum, par défaut 0.5

    Returns
    -------
    float
        Facteur de pic u, tel que u*rms = valeur pic
    """
    euler = 0.577215
    #d'abord on met de côté la valeur de base pour un processus à bande étroite
    BASE = sqrt(2*log(n0p*T))
    #la détermination du facteur de pic à partir d'une probabilité est (cf irvine)
    U = (BASE + euler/BASE) * sqrt(-log(1-(1-alpha)**(1/(n0p*T))) / log(n0p*T))
    return U

def peak_vanmarcke(n0p : float, T : float, p : float = 0.5, amort : float = 0.05) -> float:
    """
    Calcul du facteur de peak par valeur approché de Vanmarcke

    Parameters
    ----------
    n0p : float
        Fréquence centrale (nombre de passage à zeros moyen par seconde)
    T : float
        Durée du signal
    p : float, optional
        Fractile, par défaut 0.5
    amort : float, optional
        Amortissement reduit, by default 0.05

    Returns
    -------
    float
        Facteur de pic
    """
    omega0 = 2*np.pi*n0p
    # 2*n0p*T
    deuxn = 2*n0p*T/(-log(p))
    if deuxn < 1.:
        return 1
    else:
        xis = amort / ( 1 - exp(-2*amort*omega0*T) )
        delta = sqrt(4.*xis/np.pi) #valeur approchée pour amortissement faible
        sexp = -delta**1.2 * sqrt(np.pi * log(deuxn))
        nup2 = 2.*log(deuxn * (1. - exp(sexp)))
        nup2 = max(1.0, nup2)
        return sqrt(nup2)


def acce_filtre_CP(vale_acce : np.ndarray, dt : float, fcorner : float, amoc : float =1.0) -> np.ndarray:
    """
    filtre corner frequency wcp (modele Clough&Penzien)

    Parameters
    ----------
    vale_acce : np.ndarray
        vecteur des accélérations
    dt : float
        pas de temps
    fcorner : float
        fréquence "corner" (très basse fréquence)
    amoc : float, optional
        amortissement, by default 1.0

    Returns
    -------
    np.ndarray
        vecteur accélération filtré
    """

    # CP filter/corner frequency : wcp
    wcp = fcorner * 2.0 * np.pi
    N = len(vale_acce)
    # discretisation
    OM = np.pi / dt
    dw = 2.0 * OM / N
    N2 = N // 2 + 1
    ws0 = np.arange(0.0, (N2 + 1) * dw, dw)
    ws = ws0[:N2]
    acce_in = np.fft.fft(np.array(vale_acce))
    hw2 = ws**2 / ((wcp**2 - ws**2) + 2.0 * amoc * 1j * wcp * ws)
    Yw = [a * b for a, b in zip(-hw2, acce_in[:N2])]
    # if N % 2 == 0:  # nombre pair
    #     ni = 1
    # else:  # nombre impair
    #     ni = 0
    ni = 0 if N % 2 else 0
    for kk in range(N2 + 1, N + 1):
        Yw.append(Yw[N2 - ni - 1].conjugate())
        ni = ni + 1
    acce_out = np.fft.ifft(Yw).real
    return acce_out

def DSP2ACCE1D(psd, rv=None):
    df = psd.x[1] - psd.x[0]
    nfreq2 = len(psd.x)
    nfreq = nfreq2 * 2

    if rv is None:
        # rv = np.random.normal(0.0, 1.0, nfreq) + 1j * np.random.normal(0.0, 1.0, nfreq)
        rv = np.exp(1j*np.random.normal(0.0, 2*np.pi, nfreq))

    rv1 = rv[0:nfreq2]
    rv2 = rv[nfreq2:]
    CS = np.array([0 + 1j * 0] * nfreq)

    for i in range(nfreq2):
        vale_i = sqrt(psd.y[i])
        CS[nfreq2 + i] = vale_i * rv1[i]
        CS[nfreq2 - i - 1] = vale_i * rv2[i]
        # CS[nfreq2 - i - 1] = vale_i * rv1[i]
    SX = np.fft.ifft(CS) * nfreq
    ha = np.exp(-1j * np.pi * np.arange(nfreq) * (1 - 1 / nfreq))
    Xt = sqrt(df) * (SX * ha).real
    return Xt