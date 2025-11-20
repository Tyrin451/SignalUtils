import numpy as np
from scipy.signal import lfilter
from math import sqrt, cos, sin, exp

def lfilterResponse(freq : float, damping : float, 
            time : np.ndarray, excitation : np.ndarray, method : str = 'Smallwood') -> np.array:
    """
    Fonction de simulation de réponse d'un système 1ddl par la méthode de filtre discret
    TODO: ajouter les réponses en vitesse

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
    method : str, optional
        method : "Kelly-Richman" ou "Smallwood" (défault)

    Returns
    -------
    np.array
        array[i,j] avec i=0(déplacement)/1(vitesse)/2(acceleration) et j le temps

    Raises
    ------
    NotImplementedError
        Méthode non implémentée
    """
    dt = time[1]-time[0]
    omega = 2 * np.pi * freq
    xi0 = damping
    omegad = omega*sqrt(1-xi0**2)
    E = exp(-xi0*omega*dt)
    K = omegad*dt
    C = E*cos(K)
    S = E*sin(K)
    Sp = S/K
    if method == "Kelly-Richman":
        a1 = 2*exp(-xi0*omega*dt)*np.cos(omegad*dt)
        a2 = -exp(-2*xi0*omega*dt)
        b1 = 2*xi0*omega*dt
        b2 = omega*dt*exp(-xi0*omega*dt) * ( (omega/omegad)*(1-2*(xi0**2))*sin(omegad*dt) - 2*xi0*cos(omegad*dt) )
        b3 = 0
    elif method == "Smallwood":        
        a1 = 2*C
        a2 = -E**2
        b1 = 1-Sp
        b2 = 2*(Sp-C)
        b3 = E**2-Sp
    else:
        raise NotImplementedError
    
    #coefficient pour le déplacement relatif selon Colin
    a1_rd = -2*C
    a2_rd = exp(-2*xi0*omega*dt)
    b0_rd = (1/(omega**3*dt))*(2*xi0*(C-1)+(S*omega*(2*xi0**2-1)/omegad)+omega*dt)
    b1_rd = (1/(omega**3*dt))*(-2*omega*dt*C-2*(S*omega*(2*xi0**2-1)/omegad)+2*xi0*(1-E**2))
    b2_rd = (1/(omega**3*dt))*((2*xi0+omega*dt)*E**2+(S*omega*(2*xi0**2-1)/omegad)-2*xi0*C)

    output = np.zeros([3, len(time)])
    
    output[2,:] = lfilter(np.array([b1, b2, b3]),np.array([1,-a1, -a2]), excitation, axis=0)
    
    output[0,:] = -lfilter(np.array([b0_rd, b1_rd, b2_rd]),np.array([1, a1_rd, a2_rd]), excitation, axis=0)
        
    return output
    