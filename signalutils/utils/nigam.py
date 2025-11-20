from functools import lru_cache
from math import sqrt, cos, sin, exp
import numpy as np

@lru_cache(maxsize=32)
def construct_matrix(w, xi, dt):
    """
    TODO faire une description
    """
    R = sqrt(1-xi**2)
    w_d = w*R
    
    A11 = ( (xi/R)*sin(w_d*dt) + cos(w_d*dt) ) * exp(-w*xi*dt)
    A12 = ( sin(w_d*dt) ) * exp(-w*xi*dt)/w_d
    A21 = -(w/R)*sin(w_d*dt)*exp(-w*xi*dt)
    A22 = ( cos(w_d*dt) - (xi/R)*sin(w_d*dt) ) * exp(-w*xi*dt)

    D = (2*xi**2 - 1)/(w**2*dt)
    E =  2*xi/(w**3*dt)
    
    B11 = ( (D + xi/w )*sin(w_d*dt)/w_d \
        +  ( E + 1/w**2 )*cos(w_d*dt) ) * exp(-w*xi*dt) - E
    
    B12 = -( D*sin(w_d*dt)/w_d +  E*cos(w_d*dt) ) * exp(-w*xi*dt) \
        - 1/(w**2) + E
        
    B21 = ( (D + xi/w )*(cos(w_d*dt) - (xi/R)*sin(w_d*dt) ) \
        -  ( E + 1/(w**2) )*(w_d*sin(w_d*dt) + xi*w*cos(w_d*dt)) ) * exp(-w*xi*dt) \
        + 1/(w**2*dt)
        
    B22 = -( D*(cos(w_d*dt) - (xi/R)*sin(w_d*dt)) \
            -E*(w_d*sin(w_d*dt) + xi*w*cos(w_d*dt) ) ) * exp(-w*xi*dt) - 1/(w**2*dt)
            
    A = np.array([[A11, A12],[A21, A22]])
    B = np.array([[B11, B12],[B21, B22]])
    
    return A, B

def NIGAM(freq : float, damping : float, 
            time : np.ndarray = None, excitation : np.ndarray = None, type_accel : str = "absolute") -> np.array:
    """
    Fonction de simulation de réponse d'un système 1ddl par la méthode de NIGAM

    Parameters
    ----------
    freq : float
        Fréquence du système de réponse
    damping : float
        Amortissement critique du système (<1)
    time : np.ndarray, optional
        Liste des instants de temps de l'excitation, by default None
    excitation : np.ndarray, optional
        Valeurs du signal d'entrée, by default None
    type_accel : str, optional
        'absolute' (défault) ou 'relative'

    Returns
    -------
    np.array
        array[i,j] avec i=0(déplacement)/1(vitesse)/2(acceleration) et j le temps
    """
    
    #Construction des matrice à utiliser
    dt = max(np.diff(time))
    dt2 = min(np.diff(time))
    assert abs(dt-dt2)<10e-6, f"Pas de temps non constant {dt} != {dt2}"
    
    xi = damping
    omega = 2*np.pi*freq
    A, B = construct_matrix(omega, xi, dt)
    
    output = np.zeros([3, len(time)])

    for i in range(1,len(time)):
        output[0:2,i] = A@output[0:2,i-1] + B@excitation[i-1:i+1]
    
    #acceleration absolue
    output[2,:] = -(2*xi*output[1,:] + omega**2*output[0,:])
    
    if type_accel == 'relative':
        output[2,:] -= excitation
    return output