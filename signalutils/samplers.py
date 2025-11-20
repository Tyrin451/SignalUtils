import numpy as np
from typing import Union, Tuple

class Sampler:
    """
    Objet permettant de définir l'échantillonnage temporel.

    ---
    TODO Refactoriser cette classe car la construction est étrange(builder?).
    """
    
    def __init__(self, 
                dt : Union[None, float] = None,
                freq_coupure : Union[None, float] = None,
                duration : Union[None, int] = None,
                n : Union[None, int] = None,
                **kwargs):
        """
        Pour instancier la classe il faut entrée :
            soit dt soit freq_coupure
            et
            soit duration soit n

        Args:
            dt: pas de temps
            freq_coupure: frequence de coupure du signal (echantillonnage/2)
            duration: durée du signal temporel
            n : nombre d'échantillon du signal
        """
        
        assert (dt is not None) or (freq_coupure is not None), "Renseigner soit dt soit la fréquence de coupure"
        assert (duration is not None) or (n is not None), "Renseigner soit la durée soit le nombre de point"
        
        if dt is not None:
            self.dt = dt
            self.freq_echantillonnage = 1/dt
            self.freq_coupure = self.freq_echantillonnage/2
        elif freq_coupure is not None:
            self.freq_coupure = freq_coupure
            self.freq_echantillonnage = 2*self.freq_coupure
            self.dt = 1/self.freq_echantillonnage
        else:
            raise NotImplementedError
        
        if duration is not None:
            self.duration = duration
            self.n = int(self.duration/self.dt)
        elif n is not None:
            self.n = int(n)
        else:
            raise NotImplementedError   
        
        self.duration = self.n*self.dt 
            
        #self.liste_temps = np.arange(0., self.duration, self.dt) #TODO faire une lazy méthode
        self.liste_temps = np.arange(self.n)*self.dt

        OM = np.pi / self.dt
        dw = 2*OM/self.n
        
        l_w2 = np.arange(-OM + dw/2., OM + dw/2., dw)
        l_w = np.arange(dw / 2., OM + dw / 2., dw)
        
        # parfois les listes ne sont pas bien construites
        # pour cause d'erreur num si valeurs reeles
        self.liste_temps = self.liste_temps[0: self.n]
        

        l_w2 = l_w2[0: self.n]
        l_w = l_w[0: self.n // 2]
        nbfreq = 2 * len(l_w)

        assert self.n == nbfreq, f"{self.n}!={nbfreq}"
        assert len(self.liste_temps) == self.n
        assert len(l_w2) == self.n

        #TODO faire une lazy méthode
        self.liste_w = l_w
        self.liste_w2 = l_w2
        self.liste_freq = l_w/(2*np.pi)
        self.liste_freq2 = l_w2/(2*np.pi)
    
    def keys(self):
        """ renvoi la liste des clés/arguments de l'objet """
        attributs = [label for label in dir(self) if not callable(getattr(self, label)) and label[0:2]!='__']
        return attributs
        
    def __getitem__(self,key):
        """ Fonction pour dépacketer l'objet """
        return getattr(self, key)
        
        