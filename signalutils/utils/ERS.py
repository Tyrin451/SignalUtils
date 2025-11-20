# from .integral import *
from scipy.special import erf, erfc
from math import log, atan, pi
from numpy import sqrt, exp
from scipy.optimize import fsolve
import numpy as np

import multiprocessing as mp
from typing import Tuple
N_CPU = mp.cpu_count()

from tqdm import tqdm

import logging
logger = logging.getLogger(__name__)

# from signalutils.utils.utils import peakm
# from signalutils.signals import PsdSpectrum

def _I_0(h,xi):
    """
    Integrale I_0
    """
    alpha = 2*sqrt(1-xi**2)
    beta = 2*(1-2*xi**2)
    
    output = (xi/(pi*alpha)) * log((h**2 + alpha*h + 1) / (h**2 - alpha*h + 1)) \
        + ( atan((2*h+alpha)/(2*xi)) + atan((2*h-alpha)/(2*xi)) )/pi
    
    return output

def _I_1(h,xi):
    """
    Integrale I_1
    """
    alpha = 2*sqrt(1-xi**2)
    beta = 2*(1-2*xi**2)
    
    output = ( 2/(pi*alpha) ) * ( atan((2*h-alpha)/(2*xi)) - atan((2*h+alpha)/(2*xi)) )
    
    return output

def _I_2(h,xi):
    """
    Integrale I_2
    """
    alpha = 2*sqrt(1-xi**2)
    beta = 2*(1-2*xi**2)
    
    output = (xi/(pi*alpha)) * log((h**2 - alpha*h + 1) / (h**2 + alpha*h + 1)) \
        + (atan((2*h+alpha)/(2*xi)) + atan((2*h-alpha)/(2*xi)) )/pi
    return output

def _I_3(h,xi):
    """
    Integrale I_3
    """
    alpha = 2*sqrt(1-xi**2)
    beta = 2*(1-2*xi**2)
    
    output = (xi/pi) * log((1-h**2)**2 + 4*xi**2*h**2) \
        + (beta/(pi*alpha)) * (atan((2*h-alpha)/(2*xi)) - atan((2*h+alpha)/(2*xi)))
    
    return output
           
def _I_4(h,xi):
    """
    Integrale I_4
    """
    alpha = 2*sqrt(1-xi**2)
    beta = 2*(1-2*xi**2)
    
    output = (4*xi/pi) * h + beta * _I_2(h,xi) - _I_0(h,xi)
    
    return output
           
def _I_5(h,xi):
    """
    Integrale I_5
    """
    alpha = 2*sqrt(1-xi**2)
    beta = 2*(1-2*xi**2)
    
    output = (4*xi/pi) * (h**2)/2 + beta * _I_3(h,xi) - _I_1(h,xi)
    
    return output

def filtered_DSP(DSP : list, f0 : float, xi : float) -> Tuple[float, np.array, float, float, float]:
    """
    Calcul de la réponse RMS d'une DSP à travers un système masse ressort de fréquence propre f0 et amortissement xi.
    #TODO sortir la référence : Lalanne ?
    Parameters
    ----------
    DSP : list
        Liste de couple de valeur [[frequence,valeur_DSP],...]
    f0 : float
        Fréquence du filtre
    xi : float
        Amortissement du filtre (amortissement critique)

    Returns
    -------
    tuple
        z_rms : renvoi l'acceleration rms
        z_rms2 : tableau contenant la reponse en accel/vitesse/depl
        n0p : fréquence moyenne
        npp : fréquence des maximaux positif
        r: facteur d'irrégularité
    """
    DSP_chunk = [(DSP[i],DSP[i+1])  for i,_ in enumerate(DSP[:-1])]
    z_rms2 = np.zeros([len(DSP_chunk),3])
    for i,chunk in enumerate(DSP_chunk):
        f1, G1 = chunk[0]
        f2, G2 = chunk[1]
        if f1==f2:
            continue
        h1 = f1/f0
        h2 = f2/f0
        A1 = (G2-G1)/(h2-h1)
        A2 = (G1*h2-G2*h1)/(h2-h1)
        B1 = np.pi/(4*xi*(2*np.pi)**4*f0**3)
        B2 = np.pi/(4*xi*(2*np.pi)**2*f0)
        B3 = (np.pi*f0)/(4*xi)
        # réponse en z_rms
        z_rms2[i,0] = B1 * (A1*(_I_1(h2,xi)-_I_1(h1,xi)) + A2*(_I_0(h2,xi)-_I_0(h1,xi)))
        # réponse dérivée de z_rms
        z_rms2[i,1] = B2 * (A1*(_I_3(h2,xi)-_I_3(h1,xi)) + A2*(_I_2(h2,xi)-_I_2(h1,xi)))
        # réponse dérivée seconde 
        z_rms2[i,2] = B3 * (A1*(_I_5(h2,xi)-_I_5(h1,xi)) + A2*(_I_4(h2,xi)-_I_4(h1,xi)))
        
    if z_rms2.shape[0] > 1:
        z_rms = np.sqrt(np.sum(z_rms2,axis=0))
    else:
        z_rms = np.sqrt(z_rms2).reshape([3,1]) 
        
    #average_frequency
    n0p = 1/(2*np.pi)*z_rms[1]/z_rms[0]
    #nombre de maximaux positif par seconde
    npp = 1/(2*np.pi)*z_rms[2]/z_rms[1]
    #facteur irregularité
    r = n0p / npp
    
    return z_rms, z_rms2, n0p, npp, r

def filtered_DSP__approx(DSP : list, f0 : float, xi : float) -> Tuple[float, np.array, float, float, float]:
    """
    Calcul de la réponse RMS d'une DSP à travers un système masse ressort de fréquence propre f0 et amortissement xi.
    Version avec approximation
    TODO description à compléter

    Parameters
    ----------
    DSP : list
        Liste de couple de valeur [[frequence,valeur_DSP],...]
    f0 : float
        Fréquence du filtre
    xi : float
        Amortissement du filtre (amortissement critique)

    Returns
    -------
    tuple
        z_rms : renvoi l'acceleration rms
        z_rms2 : tableau contenant la reponse en accel/vitesse/depl
        n0p : fréquence moyenne
        npp : fréquence des maximaux positif
        r: facteur d'irrégularité
    """
    Q = 1/(2*xi)
    DSP_chunk = [(DSP[i],DSP[i+1])  for i,_ in enumerate(DSP[:-1])]
    z_rms2 = np.zeros([len(DSP_chunk),3])
    for i,chunk in enumerate(DSP_chunk):
        f1, G1 = chunk[0]
        f2, G2 = chunk[1]
        if f1==f2:
            continue
        h1 = f1/f0
        h2 = f2/f0
        A1 = (G2-G1)/(h2-h1)
        A2 = (G1*h2-G2*h1)/(h2-h1)
        B1 = np.pi/(4*xi*(2*np.pi)**4*f0**3)
        B2 = np.pi/(4*xi*(2*np.pi)**2*f0)
        B3 = (np.pi*f0)/(4*xi)
        # réponse en z_rms
        z_rms2[i,0] = B1 * (A1*(_I_1(h2,xi)-_I_1(h1,xi)) + A2*(_I_0(h2,xi)-_I_0(h1,xi)))
        # réponse dérivée de z_rms
        z_rms2[i,1] = B2 * (A1*(_I_3(h2,xi)-_I_3(h1,xi)) + A2*(_I_2(h2,xi)-_I_2(h1,xi)))
        # réponse dérivée seconde 
        z_rms2[i,2] = B3 * (A1*(_I_5(h2,xi)-_I_5(h1,xi)) + A2*(_I_4(h2,xi)-_I_4(h1,xi)))

        if f0 >= f1 and f0 <= f2:
            Gx0 = (G2-G1)/(f2-f1) * (f0-f1) + G1
        
    if z_rms2.shape[0] > 1:
        z_rms = np.sqrt(np.sum(z_rms2,axis=0))
    else:
        z_rms = np.sqrt(z_rms2).reshape([3,1]) 
        
    #average_frequency
    n0p = 1/(2*np.pi)*z_rms[1]/z_rms[0]
    #nombre de maximaux positif par seconde
    npp = 1/(2*np.pi)*z_rms[2]/z_rms[1]
    #facteur irregularité
    r = n0p / npp
    #TODO c'est quoi ce truc ?
    z_approx = np.sqrt(np.pi*f0*Q*Gx0/2)/(2*np.pi*f0)**2
    
    return z_approx, z_rms2, n0p, npp, r


def Q_peak(z0 : float, z_rms : float, r : float) -> float:
    """
    Fonction qui retourne la probabilité d'apparition d'un pic d'amplification z0/zrms donné

    Parameters
    ----------
    z0 : float
        Valeur de z0
    z_rms : float
        Valeur de z_RMS
    r : float
        Facteur d'irrégularité

    Returns
    -------
    float
        Probabilité d'apparition de pic
    """
    u0 = z0 / z_rms
    U = u0 / sqrt(1-r**2)
    # Q = 0.5 * erfc(U/sqrt(2)) + 0.5*r*np.exp(-(u0**2)/2) * (1+erf(r*U/sqrt(2)))
    Q = 0.5 * ( 1 - erf( u0/sqrt( 2*(1-r**2) ) ) 
       + r * exp(-0.5*u0**2) * ( 1 + erf( r*u0 / sqrt(2*(1-r**2) ) ) ) )
    return Q

def Q_solve(npp : float, T : float, z_rms : float, r : float):
    """
    Renvoi l'amplification maximum qui peut apparaitre en moyenne sur une durée donnée

    Parameters
    ----------
    npp : float
        Fréquence des maximaux positif
    T : float
        Durée d'observation
    z_rms : float
        Valeurs RMS (constante au cours du temps)
    r : float
        Facteur d'irrégularité
    
    Returns
    -------
    float
        Valeur maximale moyenne
    """
    def error(z0):
        Q0 = Q_peak(z0, z_rms, r)
        return (Q0*npp*T - 1)**2 #objectif trouvé le u0 qui donne Q0 sur le temps T
    
    z0 = fsolve(error, 2*z_rms,xtol=1e-03)
    
    return z0[0]

def ERS(f0_range : np.ndarray, xi : float, DSP : list, T : float) -> np.ndarray:
    """
    Calcul du spectre de réponse extrème.

    Parameters
    ----------
    f0_range : np.ndarray
        Liste de fréquence
    xi : float
        Amortissement
    DSP : list
        Spectres DSP sous forme de couple fréquence/valeur
    T : float
        Temps d'observation

    Returns
    -------
    np.ndarray
        Spectre de réponse extrème
    """
    z0 = np.zeros(len(f0_range))
    
    for i,f0 in tqdm(enumerate(f0_range), total=len(f0_range)):
        z_rms, z_rms2, n0p, npp, r = filtered_DSP(DSP, f0, xi)
        z0[i] = (2*np.pi*f0)**2 * Q_solve(npp, T, z_rms, r)
    return z0

# def ERS_fast(f0_range : np.ndarray, xi : float, DSP : PsdSpectrum, T : float) -> np.ndarray:
#     z0 = np.zeros(len(f0_range))
#     for i,f0 in tqdm(enumerate(f0_range), total=len(f0_range)):
#         w_0 = f0 * 2.0 * np.pi
#         w = f0_range * 2.0 * np.pi
#         h_resp = 1 / ((w_0**2 - w**2) ** 2 + 4.0 * xi**2 * w_0**2 * w**2)
#         DSP_RESP = PsdSpectrum(DSP.x, DSP.y * h_resp)
#         npeakm, m0i = peakm(0.5, T, w, DSP_RESP)
#         z0[i] = (2*np.pi*f0)**2 * npeakm * np.sqrt(m0i)
#     return z0
    
def paraERS(f0_range : np.ndarray, xi : float, DSP : list, T : float):
    """version calcul parallèle de la fonction ERS"""
    list_args = [[[f],xi,DSP,T] for f in f0_range]
    with mp.Pool(processes=N_CPU) as pool:
        result = pool.starmap(ERS, list_args)
    return np.array(result)

def SRO_RMS(f0_range : np.ndarray, xi : float, DSP, k : float =1) -> np.array:
    """
    Calcul du spectre k*rms
    TODO regarder pour regrouper les fonctions ERS et SRO_RMS
    La différence est que SRO_RMS ne prend pas le temps d'observation.
    Pas d'amplification par Q_solve

    Parameters
    ----------
    f0_range : np.ndarray
        Liste de fréquence
    xi : float
        Amortissement
    DSP : _type_
        Spectres DSP sous forme de couple fréquence/valeur
    k : float, optional
        facteur, by default 1

    Returns
    -------
    np.array
        Spectre RMS * k
    """
    z0 = np.zeros(len(f0_range))
    for i,f0 in enumerate(f0_range):
        z_rms, z_rms2, n0p, npp, r = filtered_DSP(DSP, f0, xi)
        z0[i] = (2*np.pi*f0)**2 * z_rms[0]
    return k*z0

def ERS_approx(f0_range : np.ndarray, xi : float, DSP, T : float) -> np.array:
    """
    ERS_approx 
    TODO à regarder c'est quoi l'amplification RMS*np.sqrt(2*np.log(n0p*T))
    simplification de l'apparition d'un pic ?

    Parameters
    ----------
    f0_range : np.ndarray
        _description_
    xi : float
        _description_
    DSP : _type_
        _description_
    T : float
        _description_

    Returns
    -------
    np.array
        _description_
    """
    z0 = np.zeros(len(f0_range))
    for i,f0 in enumerate(f0_range):
        z_rms, z_rms2, n0p, npp, r = filtered_DSP(DSP, f0, xi)
        z0[i] = (2*np.pi*f0)**2 * z_rms[0] * np.sqrt(2*np.log(n0p*T))
    return z0

def ERS_approx2(f0_range : np.ndarray, xi : float, DSP, T : float) -> np.array:
    """
    ERS_approx2 
    TODO à regarder, simplification de l'amplification d'un pic plus simplification du zrms

    Parameters
    ----------
    f0_range : np.ndarray
        _description_
    xi : float
        _description_
    DSP : _type_
        _description_
    T : float
        _description_

    Returns
    -------
    np.array
        _description_
    """
    z0 = np.zeros(len(f0_range))
    for i,f0 in enumerate(f0_range):
        z_rms, z_rms2, n0p, npp, r = filtered_DSP__approx(DSP, f0, xi)
        z0[i] = (2*np.pi*f0)**2 * z_rms * np.sqrt(2*np.log(n0p*T))
    return z0