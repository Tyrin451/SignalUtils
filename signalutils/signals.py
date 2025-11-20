import logging
import numpy as np
from tqdm import tqdm

from scipy.interpolate import interp1d
from scipy.fft import fft, fftfreq
from scipy.signal import lfilter, periodogram, welch

#Gestion compatibilité vers nouvelle version de scipy
try:
    from scipy.integrate import cumtrapz
except ImportError:
    from scipy.integrate import cumulative_trapezoid as cumtrapz

from math import sqrt, cos, sin, exp

from typing import Union, Tuple#, Self

from signalutils.utils.nigam import NIGAM
from signalutils.utils.lfilter_resp import lfilterResponse
from signalutils.utils.ERS import ERS, SRO_RMS
from signalutils.utils.utils import linlin_rms, loglog_rms
from signalutils.utils.utils import peak_vanmarcke, butter_lowpass_filter
from signalutils.utils.utils import DSP2ACCE1D, acce_filtre_CP
from signalutils.utils.modulator import ModulatorJH
from signalutils.samplers import Sampler

#TODO faire une version compilé pour python 3.12
try:
    from signalutils.utils.cython.spec_osci import spec_osci
except ModuleNotFoundError:
    spec_osci = None

logger = logging.getLogger(__name__)

class Signal:
    """
    Classe de base pour la définition de signaux temporel ou fréquentiel.
    """

    def __init__(self, x: np.ndarray, y: np.ndarray, **kwargs):
        self.x = np.array(x)
        self.y = np.array(y)
        assert len(self.x) == len(self.y), "Longueur non égale %i != %i".format(
            len(self.x), len(self.y)
        )
        self.config = kwargs

    def __repr__(self) -> str:
        return f"{type(self)}"

    def __str__(self) -> str:
        label, units = [self.config.get(lab, "None") for lab in ["label", "units"]]
        output = f"Nom : {label} - Unités : {units}\n"
        output += f"Taille : {len(self.x)}"
        return output

    @property
    def x(self):
        return self._x

    @x.setter
    def x(self, x):
        if hasattr(self, "_x"):
            self._clean_cached()
        self._x = x

    @property
    def y(self):
        return self._y

    @y.setter
    def y(self, y):
        if hasattr(self, "_y"):
            self._clean_cached()
        self._y = y

    def _clean_cached(self) -> None:
        """Nettoyage des valeurs en cache"""
        _ = [
            setattr(self, label, None)
            for label in dir(self)
            if not callable(getattr(self, label)) and label[0:7] == "_cached"
        ]

    @property
    def min(self) -> float:
        """Retourne la valeur min du signal"""
        self._cached_min = np.min(self.y)
        return self._cached_min

    @property
    def max(self) -> float:
        """Retourne la valeur max du signal"""
        self._cached_max = np.max(self.y)
        return self._cached_max

    @property
    def maxabs(self) -> float:
        """Retourne la valeur maximum absolu du signal"""
        self._cached_maxabs = np.max(np.abs(self.y))
        return self._cached_maxabs

    def eval(self, x0: Union[float, list, np.ndarray], extrapolate : bool = False) -> Union[float, np.ndarray]:
        """
        Fonction d'évaluation du signal en utilisant une fonction d'interpolation linéaire.

        Parameters
        ----------
        x0 : Union[float, list, np.ndarray]
            Point ou liste de points à extraire

        Returns
        -------
        Union[float, np.ndarray]
            Valeur ou liste de valeurs interpolé
        
        Examples
        --------
        >>> x = np.array([0,10])
        >>> y = np.array([0,20])
        >>> signal = Signal(x,y)
        >>> signal.eval([1,6,5])
        array([2,12,10])
        """
        if extrapolate:
            f = interp1d(self.x, self.y, fill_value='extrapolate')
        else:
            f = interp1d(self.x, self.y)
        try:
            return f(x0)
        except ValueError:
            print(x0, np.max(self.x))  # TODO faire un log
            raise

    def resample(self, x0: np.ndarray, extrapolate : bool = False):
        """
        Fonction de rééchantillonnage

        Parameters
        ----------
        x0 : np.ndarray
            tableau des nouvelle valeur
        extrapolate : bool
            active une extrapolation linéaire dans le cas ou l'on est en dehors du domaine défini

        Returns
        -------
        Self
            Nouveau signal rééchantillonné
        
        Examples
        --------
        >>> x = np.array([0, 10, 10, 20, 20, 50, 50, 60, 60, 500])
        >>> y = np.array([0,  0,  1,  1,  0,  0,  1,  1,  0,   0])
        >>> signal = PsdSpectrum(x,y)
        >>> S = Sampler(freq_coupure=500, n=510)
        >>> signal_resampled = signal.resample(S.liste_freq)
        """
        self_type = type(self)
        return self_type(x0, self.eval(x0, extrapolate))

    def scale(self, factor: float = 1.0) -> None:
        """
        Applique un facteur d'amplification au signal.

        Parameters
        ----------
        factor : float, optional
            facteur d'échelle, par défaut 1.0
        """
        self.y = factor * self.y

    @property
    def values(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extraction des valeurs du signal sous forme de tuple

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            abcisse et ordonnée du signal
        
        Examples
        --------
        >>> x = np.array([1,3])
        >>> y = np.array([1,3])
        >>> signal = Signal(x,y)
        >>> xs, ys =  signal.values
        """
        return self.x, self.y
    
    def save(self, filename : str) -> None:
        """
        Ecriture du signal vers un fichier texte

        Parameters
        ----------
        filename : str
            Nom du fichier
        
        Examples
        --------
        >>> S = Sampler(dt=1e-3, duration=5)
        >>> sinus1 = sinewave(4, 10, **S)
        >>> sinus1.save('sinus.csv')
        """
        output = np.vstack([self.x, self.y])
        index = self.config.get('x_label', 'index')
        if unit := self.config.get('x_unit', ''):
            index_units = '[{}]'.format(unit)
        else:
            index_units = ''
        value = self.config.get('y_label', 'amplitude')
        if unit := self.config.get('y_unit', ''):
            value_units = '[{}]'.format(unit)
        else:
            value_units = ''
        header_txt = f'{index}{index_units}, {value}{value_units}'
        np.savetxt(filename, output.T, delimiter=",", header=header_txt)


class TimeSignal(Signal):
    """
    Classe représentant un signal temporel.
    """

    def __init__(self, x: np.ndarray, y: np.ndarray, **kwargs):
        super().__init__(x, y, **kwargs)

    @property
    def duration(self) -> float:
        """Retourne la durée du signal"""
        self._cached_min_duration = self.x[-1] - self.x[0]
        return self._cached_min_duration

    @property
    def rms(self) -> float:
        """Retourne la valeur RMS"""
        self._cached_min_rms = np.sqrt(np.var(self.y))
        return self._cached_min_rms

    @property
    def std(self) -> float:
        """Retourne l'écart-type"""
        self._cached_min_std = np.std(self.y)
        return self._cached_min_std

    @property
    def fcoupure(self) -> float:
        """Retourne la fréquence de coupure du signal"""
        dtmax = max(np.diff(self.x))
        self._cached_min_fmax = 1 / (2 * dtmax)
        return self._cached_min_fmax

    def extend(self, to_time: float, value: float = 0.0):
        """
        Fonction pour allonger la durée du signal temporelle par une valeur arbitraire.
        Args :
            value : valeur du signal ajouté
            to_time : valeur du temps final


        Parameters
        ----------
        to_time : float
            valeur du temps final, by default None
        value : float, optional
            valeur du signal ajouté, by default 0.0

        Returns
        -------
        Self
            Signal temporel allongé
        """
        if to_time < self.x[-1]:
            logging.info("Pas de valeur de temps ajouté")
            return self
        dt = self.x[-1] - self.x[-2]
        T = to_time - self.x[-1]
        N = int(T // dt)
        self.x = np.hstack([self.x, self.x[-1] + np.arange(1, N + 1) * dt])
        self.y = np.hstack([self.y, value * np.ones(N)])
        return self

    def SRO(
        self,
        f0: Union[float, np.ndarray] = 10,
        xi: Union[float, np.ndarray] = 0.05,
        method: str = "NIGAM_C",
    ) -> dict:
        """
        Calcul du spectre de réponse d'oscillateur (SRO) à partir d'un signal temporel.
        Les méthodes suivantes sont disponible : \n
            - NIGAM\n
            - NIGAM_C (Comme NIGAM mais la version compilé)\n
            - HARMO\n
            - Kelly-Richman (filtre second ordre)\n
            - Smallwood (filtre second ordre)\n

        Parameters
        ----------
        f0 : Union[float, np.ndarray], optional
            Valeurs ou liste des fréquences de réponses, by default 10
        xi : Union[float, np.ndarray], optional
            Valeurs ou liste de valeurs des amortissements, by default 0.05
        method : str, optional
            Les méthodes sont les suivantes : 'NIGAM', 'NIGAM_C','HARMO', 'Kelly-Richman', 'Smallwood'. Par défaut "NIGAM_C"

        Returns
        -------
        dict
            Cette fonction retourne un dictionnaire de spectres de réponse sous le format suivant :
            output[amort] = {0 : Spectrum, #spectre des déplacements
                        1 : Spectrum, #spectre des vitesses,
                        2 : Spectrum, #spectre des accélérations}
        Raises
        ------
        NotImplementedError
            La méthode demandé n'est pas implémentée.

        Examples
        --------
        >>> S = Sampler(dt=1e-3, duration=5)
        >>> sinus1 = sinewave(4, 10, **S)
        >>> halfsine1 = halfsine(2, 50e-3, **S)
        >>> SR = Sampler(freq_coupure=500, n=2048)
        >>> SRO_1 = sinus1.SRO(SR.liste_freq, 0.05, method='NIGAM_C')
        >>> SRO_2 = halfsine1.SRO(SR.liste_freq, 0.05, method='NIGAM_C')
        """

        if isinstance(f0, float) or isinstance(f0, int):
            f0 = [
                f0,
            ]
        if isinstance(xi, float):
            xi = [
                xi,
            ]

        # initialisation du tableau de réponse
        spectres = np.zeros([len(xi), 3, len(f0)])

        logging.info(f"Calcul du SRO par la methode {method}")

        if method == "NIGAM":
            for i, xi0 in enumerate(xi):
                result = np.max(
                    np.abs([NIGAM(f, xi0, self.x, self.y) for f in f0]), axis=2
                )
                spectres[i, :, :] = result.T
        elif method == "HARMO":
            for i, xi0 in enumerate(xi):
                N = len(self.x)
                dw = 2 * np.pi / self.duration
                N2 = N // 2 + 1
                ws0 = np.arange(0, (N2 + 1) * dw, dw)
                ws = ws0[:N2]

                # FFT du signal d'entrée
                fft_in = np.fft.fft(self.y)

                for j, f in enumerate(f0):
                    w0 = 2 * np.pi * f
                    hw2 = 1 / ((w0**2 - ws**2) + 2 * xi0 * 1j * w0 * ws)
                    Yw = list(hw2 * fft_in[:N2])
                    if N % 2 == 0:
                        ni = 1
                    else:
                        ni = 0
                    for k in range(N2 + 1, N + 1):
                        Yw.append(Yw[N2 - ni - 1].conjugate())
                        ni = ni + 1
                    acce_out = np.fft.ifft(Yw).real
                    max_resp = np.max(np.abs(acce_out))

                    spectres[i, 0, j] = w0**0 * max_resp
                    spectres[i, 1, j] = w0**1 * max_resp
                    spectres[i, 2, j] = w0**2 * max_resp
        elif method in ["Kelly-Richman", "Smallwood"]:
            for i, xi0 in enumerate(xi):
                omega = 2 * np.pi * f0
                for j, freq in enumerate(f0):
                    resp = lfilterResponse(freq, xi0, self.x, self.y, method)
                    max_resp = np.max(np.abs(resp))

                    spectres[i, 0, j] = max_resp / (omega[j] ** 2)
                    spectres[i, 1, j] = max_resp / omega[j]
                    spectres[i, 2, j] = max_resp
        elif method == "NIGAM_C":
            if spec_osci is None:
                logging.warning("Module spec_osci non disponible, utilisation de la version Python (plus lente).")
                # Fallback to NIGAM python implementation
                for i, xi0 in enumerate(xi):
                    result = np.max(
                        np.abs([NIGAM(f, xi0, self.x, self.y) for f in f0]), axis=2
                    )
                    spectres[i, :, :] = result.T
            else:
                spectres = spec_osci(self.x, self.y, f0, xi)
        else:
            raise NotImplementedError(f"Méthode {method} non implémentée")

        return {
            xi0: {j: Spectrum(f0, spectres[i, j, :]) for j in range(3)}
            for i, xi0 in enumerate(xi)
        }

    def fft(self) -> "Spectrum":
        """
        Transformé FFT du signal
        """
        N = len(self.x)
        y_fft = 2.0 / N * np.abs(fft(self.y)[: N // 2])
        dt = min(np.diff(self.x))
        x_fft = fftfreq(N, dt)[: N // 2]
        # x_fft = np.linspace(0.,self.fcoupure, N)
        return Spectrum(x_fft, y_fft)

    def psd(self, method: str = "periodogram") -> "PsdSpectrum":
        """
        Calcul la densité spectrale de puissance d'un signal

        Parameters
        ----------
        method : str, optional
            Méthode de construction de la DSP "periodogram" ou "welch", par défaut "periodogram"

        Returns
        -------
        PsdSpectrum
            DSP de sortie
        """
        if method == "periodogram":
            f, PSD = periodogram(self.y, fs=2 * self.fcoupure, scaling="density")
        elif method == "welch":
            f, PSD = welch(
                self.y, fs=2 * self.fcoupure, scaling="density", nperseg=1024
            )
        return PsdSpectrum(f, PSD)

    def derivative(self) -> "TimeSignal":
        """Renvoie le signal temporel dérivée par rapport au temps"""
        return TimeSignal(self.x[:-1], np.diff(self.y) / np.diff(self.x))

    def integrate(self, initial=0) -> "TimeSignal":
        """
        Renvoie le signal temporel intégré.

        Parameters
        ----------
        initial : int, optional
            Valeur du signal intégré au temps initial, by default 0

        Returns
        -------
        TimeSignal
            Signal intégré
        """
        return TimeSignal(self.x, cumtrapz(self.y, self.x, initial=initial))
        # res = np.cumsum(np.diff(self.x) * (self.y[1:] + self.y[:-1]) / 2.0)
        # return TimeSignal(self.x[:-1], res)


class Spectrum(Signal):
    """
    Classe dérivée de signaux fréquentiel.
    #TODO manque Spectrum -> DSP /  Spectrum -> Time -> DSP ?
    """

    def __init__(self, x: np.ndarray, y: np.ndarray, **kwargs):
        """Constructeur de classe"""
        super().__init__(x, y, **kwargs)

    @property
    def ZPV(self):
        """Zero period Value : Accélération de fin de spectre"""
        self._cached_min_ZPV = self.y[-1]
        return self._cached_min_ZPV
    
    def psd(self, xi=0.02, T=30):
        """
        xi = amortissement du spectre cible

        Ici le but est de trouver une DSP qui produit un temporelle compatible avec un SRO cible.
        On commence avec une DSP bruit blanc
        On calcule le SRO
        On regarde par bande de fréquence S/Scible et on adapte la DSP
        On recommence

        il faudra tester avec des réalisations temporelles voir si c'est équivalent
        """
        # estimation de la DSP approximée
        DSP = []
        for f, vale_sro in zip(self.x, self.y):
            nu_peak = peak_vanmarcke(n0p=f, T=T, p=0.5, amort=xi)
            v1 = 1.0 / (f * (np.pi / (2.0 * xi) - 2.0))
            v2 = (vale_sro**2) / nu_peak**2
            len_DSP=len(DSP)
            v3 = 2.0 * np.trapz(np.array(DSP), 2*np.pi*np.array(self.y[:len_DSP]))
            v4 = v1 * (v2 - v3)
            DSP.append(max(v4, 0.0))

        #filtrage par butterworth de la DSP
        sampling_freq = self.x[-1]
        freq_zpa = sampling_freq//2
        DSP_lowpass = butter_lowpass_filter(DSP, cutoff=freq_zpa, fs=sampling_freq, order=10)
        # DSP_output = PsdSpectrum(self.x, DSP)
        DSP_lowpass[DSP_lowpass<0] = 0
        DSP_output = PsdSpectrum(self.x, DSP_lowpass)
        logger.debug(f"Filtre butterworth : {sampling_freq=}hz {freq_zpa=}hz")
        DSP_output.save("DSP_output.csv")

        N_ITER = 5
        # nz = np.nonzero(vale_sro)
        for i in range(N_ITER):
            logger.debug(f"Itération : {i}/{N_ITER}")
            SRO_new = DSP_output.ERS(self.x, xi, T, fast=True)
            # factm = np.ones(len(DSP_output.y))
            factm = self.y / SRO_new.y
            try:
                assert not any(np.isnan(factm))
            except AssertionError:
                print(f"{factm=}")
                print(f"{self.y=}")
                print(f"{SRO_new.y=}")
                raise
            # logger.debug(f"{factm=}")
            DSP_output.y = DSP_output.y * factm**2

        return DSP_output


class PsdSpectrum(Signal):
    """
    Classe dérivée de signaux fréquentiel DSP.
    """

    def __init__(self, x: np.ndarray, y: np.ndarray, **kwargs):
        """Constructeur de classe"""
        self.metho_interp = "lin-lin"
        super().__init__(x, y, **kwargs)

    def realize_to_time(self, rv : Union[None, np.ndarray] = None) -> "TimeSignal":
        """
        Génération d'un signal temporel aléatoire à partir du spectre DSP
        https://gitlab.com/codeaster/src/-/blob/main/code_aster/MacroCommands/Utils/random_signal_utils.py -> DSP2ACCE1D

        # IN: f_dsp: dsp function for of list frequencies lw2 on (0, OM)
        #     rv: realisation du vecteur de variables aleatoires gaussiennes complexe
        # OUT: Xt: trajectoire du processus gaussien stationnaire normalise (m=0, ect=1)

        Parameters
        ----------
        rv : Union[None, np.ndarray], optional
            Vecteur d'initialisation aléatoire, par défaut None

        Returns
        -------
        TimeSignal
            Réalisation temporelle du signal.
        """
        N = len(self.x)
        sampler = Sampler(freq_coupure=self.x[N-1], n=2*N)
        T = sampler.duration//3
        # hmod = ModulatorJH(duree_phase_forte=T)
        # hmod.run(sampler.liste_temps, sampler.duration)
        Xt = DSP2ACCE1D(self)
        # Yt = Xt*hmod.fonc_modul
        Yt = Xt
        # Yt = acce_filtre_CP(vale_acce=Yt, dt=sampler.dt, fcorner=0.1)
        return TimeSignal(sampler.liste_temps, Yt)

    @property
    def moments(self) -> dict:
        """
        Retourne les moments spectraux de la DSP
        #TODO faire une lazy methode
        """
        self._cached_min_M = {}
        self._cached_min_M[0] = np.trapz(self.y, self.x)
        self._cached_min_M[1] = (2 * np.pi) * np.trapz(self.y * np.abs(self.x), self.x)
        self._cached_min_M[2] = (2 * np.pi) ** 2 * np.trapz(
            self.y * (self.x) ** 2, self.x
        )
        self._cached_min_M[4] = (2 * np.pi) ** 4 * np.trapz(
            self.y * (self.x) ** 4, self.x
        )
        return self._cached_min_M

    @property
    def rms(self) -> float:
        """Retourne la valeur RMS"""
        if self.metho_interp == "lin-lin":
            self._cached_min_rms = linlin_rms(self.x, self.y)
        elif self.metho_interp == "log-log":
            self._cached_min_rms = loglog_rms(self.x, self.y)
        else:
            raise NotImplementedError
        return self._cached_min_rms

    @property
    def n0p(self) -> float:
        """Retourne la fréquence moyenne"""
        M = self.moments  # TODO faire une lazy method
        self._cached_min_n0p = sqrt(M[2] / M[0]) / (2 * np.pi)
        return self._cached_min_n0p

    @property
    def npp(self) -> float:
        """Retourne la fréquence de pic positif"""
        M = self.moments  # TODO faire une lazy method
        self._cached_min_npp = sqrt(M[4] / M[2]) / (2 * np.pi)
        return self._cached_min_npp

    @property
    def bandwidth(self) -> float:
        """Retourne la largeur de bande du signal"""
        M = self.moments  # TODO faire une lazy method
        self._cached_min_bandwidth = sqrt(1.0 - M[1] ** 2 / (M[0] * M[2]))
        return self._cached_min_bandwidth

    @property
    def r(self) -> float:
        """Retourne la fréquence de pic positif"""
        self._cached_min_r = self.n0p / self.npp
        return self._cached_min_r

    def ERS(self, f0: np.ndarray, xi: float, T: float, fast : bool = False) -> "Spectrum":
        """
        Calcul de Spectre de Reponse Extreme à partir d'une DSP

        Parameters
        ----------
        f0 : np.ndarray
            liste des fréquences sur lesquels calculé le spectre de réponse
        xi : float
            amortissement à considérer
        T : float
            Durée du signal DSP (temps d'observation)

        Returns
        -------
        Spectrum
            Spectre de réponse extrème
        """

        def ERS_fast(f0_range : np.ndarray, xi : float, DSP : PsdSpectrum, T : float) -> np.ndarray:
            z0 = np.zeros(len(f0_range))
            w = f0_range * 2.0 * np.pi
            for i,f0 in tqdm(enumerate(f0_range), total=len(f0_range)):
                w_0 = f0 * 2.0 * np.pi
                a1 = ((w_0**2)-w**2)**2
                a2 = 4*(xi**2)*(w_0**2)*(w**2)
                h_resp = 1 / (a1 + a2)
                DSP_IN = PsdSpectrum(DSP.x, DSP.y)
                DSP_RESP = PsdSpectrum(DSP.x, DSP.y * h_resp)
                n0p = DSP_RESP.n0p
                npeakm = peak_vanmarcke(n0p=n0p, T=T, p=0.5, amort=0.05)
                try:
                    z0[i] = (2*np.pi*f0)**2 * npeakm * DSP_RESP.rms
                except ValueError:
                    logger.debug(f"{DSP_RESP.values=}")
                    logger.debug(f"{h_resp[0:5]=}")
                    logger.debug(f"{w_0=}")
                    DSP_IN.save('DSP_in.csv')
                    DSP_RESP.save('DSP_resp.csv')
                    raise
            return z0

        if fast:
            output = ERS_fast(f0, xi, self, T)
        else:
            DSP = list(zip(*self.values))
            output = ERS(f0, xi, DSP, T)
        return Spectrum(f0, output)

    def SRO_RMS(self, f0: np.ndarray, xi: float, k: float = 1) -> "Spectrum":
        """
        Calcul du spectre de réponse de niveau RMS à partir d'une DSP.
        L'idée est d'apportée une estimation de la valeur atteinte pour 1*sigma, 2*sigma ou 3*sigma.

        Parameters
        ----------
        f0 : np.ndarray
            liste des fréquences sur lesquels calculé le spectre de réponse
        xi : float
            amortissement à considérer
        k : float, optional
            amplification, par défaut 1

        Returns
        -------
        Spectrum
            Spectre de réponse RMS * k
        """
        DSP = list(zip(*self.values))
        output = SRO_RMS(f0, xi, DSP, k)
        return Spectrum(f0, output)
