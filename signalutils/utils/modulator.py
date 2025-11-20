import numpy as np
from scipy.optimize import fmin

def f_ARIAS(ta, acce, norme):
    acce2 = np.array(acce) ** 2
    arias = np.trapz(acce2, ta)  # energie
    arias = arias * np.pi / (2.0 * norme)  # indic Arias
    return arias

def f_ARIAS_TSM(ta, acce, norme):
    arias = f_ARIAS(ta, acce, norme)  # indic Arias
    ener = arias * (2.0 * norme) / np.pi
    acce2 = np.array(acce) ** 2
    cumener = np.array([np.trapz(acce2[0 : ii + 1], ta[0 : ii + 1]) for ii in range(len(ta))])
    fract = cumener / ener
    n1 = np.searchsorted(fract, 0.05)
    n2 = np.searchsorted(fract, 0.95)
    #      n45= NP.searchsorted(fract,0.45)
    TSM = ta[n2] - ta[n1]
    T1 = ta[n1]
    T2 = ta[n2]
    return arias, TSM, T1, T2

def f_ENER_qt(ta, acce, n1, n2):
    acce2 = acce**2
    ener = np.trapz(acce2, ta)  # energie totale
    P1 = np.trapz(acce2[0:n1], ta[0:n1]) / ener
    P2 = np.trapz(acce2[0:n2], ta[0:n2]) / ener
    return ener, P1, P2


# -----------------------------------------------------------------
#     FONCTION DE MODULATION Gamma
# ----------------------------------------------------------------
# fonction de modulation gamma:  calcul pour liste de freq (normalisee si
# a1=1.0)


def fonctm_gam(ltemps, a1, a2, a3):
    qt = np.array([a1 * tt ** (a2 - 1) * np.exp(-a3 * tt) for tt in ltemps])
    return qt


# fonction de modulation gamma: fonction cout pour identification des
# parametres


def f_opta(x0, ltemps, n1, n2):
    alpha = x0[0]
    beta = x0[1]
    if alpha <= 1.0:
        resu = 10.0
    elif beta < 0.0:
        resu = 1000.0
    else:
        qt = fonctm_gam(ltemps, 1.0, alpha, beta)
        ener, PINI, PFIN = f_ENER_qt(ltemps, qt, n1, n2)
        resu = np.sqrt((PINI - 0.05) ** 2 + (PFIN - 0.95) ** 2)
    return resu


# -----------------------------------------------------------------
#     FONCTION DE MODULATION Jennnings & Housner
# -----------------------------------------------------------------


def f_opt1(t1, ltemps, TS, a1, a2):
    T1 = t1[0]
    T2 = T1 + TS
    qt = fonctm_JetH(ltemps, T1, T2, a1, a2)
    n1 = np.searchsorted(ltemps, T1)
    ener, PINI, PFIN = f_ENER_qt(ltemps, qt, n1, n1)
    residu = np.sqrt((PINI - 0.05) ** 2)
    return residu


def f_opt2(x0, ltemps, T1, TS):
    T2 = T1 + TS
    a1 = x0[0]
    a2 = x0[1]
    qt = fonctm_JetH(ltemps, T1, T2, a1, a2)
    n2 = np.searchsorted(ltemps, T2)
    n1 = np.searchsorted(ltemps, T1)
    ener, PINI, PFIN = f_ENER_qt(ltemps, qt, n1, n2)
    residu = np.sqrt((PFIN - 0.95) ** 2)
    return residu


# fonction de modulation Jennings & Housner normalisee


def fonctm_JetH(ltemps, T1, T2, a1, a2):
    qt = []
    for tt in ltemps:
        if tt < T1:
            qt.append((tt / T1) ** 2)
        elif tt < T2:
            qt.append(1.0)
        else:
            qt.append(np.exp(-a1 * (tt - T2) ** a2))
    return np.array(qt)



class Modulator:
    def __init__(self, duree_phase_forte : float, norme : float = 1):

        self.DUREE_PHASE_FORTE = duree_phase_forte
        self.norme = norme
        self.sigma = 1.0  # > il faut le calculer plus tard (GeneratorDSP) avec le facteur de pic.
        self.fonc_modul = None
        self.T1 = 0.0
        self.T2 = self.DUREE_PHASE_FORTE
    
    def calc_fonc_modul(self, sample_time, N1, N2, fqt):
        """determine amplitude of modulating function fqt"""

        int12 = np.trapz(fqt[N1:N2] ** 2, sample_time[N1:N2])
        fqt = fqt * self.sigma * np.sqrt(self.DUREE_PHASE_FORTE / int12)

        f_mod = fqt
        self.fonc_modul = f_mod


# class ModulatorGamma(Modulator):

#     """Modulator type Gamma"""

#     def run(self, sample_time, DUREE_SIGNAL):
#         T1 = self.modul_params["INST_INI"]
#         T2 = T1 + self.DUREE_PHASE_FORTE
#         x0 = [1.3, 0.25]
#         liste_t = np.arange(0.0, DUREE_SIGNAL, 0.01)
#         N1 = np.searchsorted(liste_t, T1)
#         N2 = np.searchsorted(liste_t, T2)
#         fqt_ini = fonctm_gam(liste_t, 1.0, x0[0], x0[1])
#         _, TSM, _, _ = f_ARIAS_TSM(liste_t, fqt_ini, self.norme)
#         x_opt = fmin(f_opta, x0, args=(liste_t, N1, N2))
#         a2 = x_opt[0]
#         a3 = x_opt[1]
#         fqt = fonctm_gam(sample_time, 1.0, a2, a3)
#         _, TSM, self.T1, self.T2 = f_ARIAS_TSM(sample_time, fqt, self.norme)
#         self.calc_fonc_modul(sample_time, N1, N2, fqt)


class ModulatorJH(Modulator):

    """Modulator type JH"""

    def run(self, sample_time, DUREE_SIGNAL):
        x0 = [0.5, 1.0]
        t1_ini = [2.0]
        #      identify T1 such that Inta1=0.05*Arias
        liste_t = np.arange(0.0, DUREE_SIGNAL, 0.01)
        t_opt = fmin(f_opt1, t1_ini, args=(liste_t, self.DUREE_PHASE_FORTE, 0.5, 1.0))
        T1 = t_opt[0]
        x_opt = fmin(f_opt2, x0, args=(liste_t, T1, self.DUREE_PHASE_FORTE))
        alpha = x_opt[0]
        beta = x_opt[1]
        T2 = T1 + self.DUREE_PHASE_FORTE
        N1 = np.searchsorted(liste_t, T1)
        N2 = np.searchsorted(liste_t, T2)
        fqt = fonctm_JetH(sample_time, T1, T2, alpha, beta)
        _, TSM, self.T1, self.T2 = f_ARIAS_TSM(sample_time, fqt, self.norme)
        self.calc_fonc_modul(sample_time, N1, N2, fqt)


class ModulatorConstant(Modulator):

    """Modulator type Constant"""

    def run(self, sample_time, DUREE_SIGNAL):
        fq = self.sigma
        fqt = np.array([fq] * len(sample_time))
        f_mod = TimeSignal(sample_time, fqt)
        self.fonc_modul = f_mod

