import unittest
import numpy as np
from numpy.testing import assert_array_equal

from signalutils.signals import Signal, PsdSpectrum, TimeSignal
from signalutils.samplers import Sampler
from signalutils.generators import (
    sinewave,
    halfsine,
    random_signal,
)
from signalutils.utils.nigam import NIGAM
from signalutils.utils.lfilter_resp import lfilterResponse

from math import sqrt

class Test_Signal(unittest.TestCase):
    """ Test des fonctions de la classe de base signal """
    def test_interp_signal(self):
        """ Test d'interpolation du signal """
        x = np.array([1,3])
        y = np.array([1,3])
        signal = Signal(x,y)
        self.assertEqual(signal.eval(2), 2.)
        
    def test_get_signal(self):
        """ Test des valeurs retour de signal """
        x = np.array([1,3])
        y = np.array([1,3])
        signal = Signal(x,y)
        xs, ys =  signal.values
        assert_array_equal(xs,x)
        assert_array_equal(ys,y)

    def test_interp_array(self):
        """ Test de l'interpolation d'un array """
        x = np.array([0,10])
        y = np.array([0,20])
        signal = Signal(x,y)
        output_interp = list(signal.eval([1,6,5]))
        self.assertSequenceEqual(output_interp, [2,12,10])
    
    def test_resample(self):
        """ Test du rééchantillonnage """
        x = np.array([0, 10, 10, 20, 20, 50, 50, 60, 60, 500])
        y = np.array([0,  0,  1,  1,  0,  0,  1,  1,  0,   0])
        signal = PsdSpectrum(x,y)
        S = Sampler(freq_coupure=500, n=510)
        signal_resample = signal.resample(S.liste_freq)
        self.assertIsInstance(signal_resample, PsdSpectrum)
        self.assertEqual(signal_resample.eval(11), 1)
        self.assertEqual(signal_resample.eval(70), 0)

class Test_TimeSignal(unittest.TestCase):
    """ Test des fonctions spécifique TimeSignal """
    def test_duration(self):
        """ Test de la durée """
        S = Sampler(dt=1e-3, duration=4.2)
        sinus1 = sinewave(2,10,**S)
        self.assertEqual(sinus1.duration, S.duration-S.dt)

    def test_rms(self):
        """ Test du calcul rms """
        S = Sampler(dt=1e-3, duration=4.2)
        sinus1 = sinewave(2,10,**S)
        self.assertAlmostEqual(sinus1.rms, 1/sqrt(2), delta=1e-3)

    def test_std(self):
        """ Test de l'écart-type """
        S = Sampler(dt=1e-3, duration=4.2)
        sinus1 = sinewave(2,10,**S)
        sinus2 = sinewave(2,10,**S)
        sinus2.x += 1.
        self.assertAlmostEqual(sinus2.std, sinus1.rms, delta=1e-3)
    
    def test_fcoupure(self):
        """ Test de la fréquence de coupure """
        S = Sampler(freq_coupure=100, duration=4.2)
        sinus1 = sinewave(2,10,**S)
        self.assertAlmostEqual(sinus1.fcoupure, S.freq_coupure, delta=1e-5)

    def test_extend_signal(self):
        """ Test de la fonction pour allonger le signal """
        S = Sampler(freq_coupure=100, duration=4.2)
        sinus1 = sinewave(2,10,**S)
        sinus1.extend(5, 0.)
        self.assertAlmostEqual(sinus1.duration, 5, delta=1e-5)

class Test_TimeSignal2SRO(unittest.TestCase):
    """
    Test de la conversion d'un signal temporel en SRO
    """
    def test_SRO_NIGAM(self):
        """
        Test du SRO par méthode de NIGAM 
        ---------------------------------
        paramètres :
            signal : dt=1e-3, duration=5
            réponse : freq_coupure=500, n=2048
        sorties :
            delta ZPA : 1e-3
            delta max : 1e-2
        """

        S = Sampler(dt=1e-3, duration=5)
        sinus1 = sinewave(4, 10, **S)
        halfsine1 = halfsine(2, 50e-3, **S)

        SR = Sampler(freq_coupure=500, n=2048)

        SRO_1 = sinus1.SRO(SR.liste_freq, 0.05, method='NIGAM')
        SRO_2 = halfsine1.SRO(SR.liste_freq, 0.05, method='NIGAM')

        self.assertAlmostEqual(SRO_1[0.05][2].ZPV, 2, delta=1e-3)
        self.assertAlmostEqual(SRO_2[0.05][2].ZPV, 2, delta=1e-3)

        Q = 1/(2*0.05)
        self.assertAlmostEqual(SRO_1[0.05][2].max, 2*Q, delta=1e-2)
        self.assertAlmostEqual(SRO_2[0.05][2].max, 2*1.64716, delta=1e-2)

    def test_SRO_NIGAMC(self):
        """ 
        Test du SRO par méthode de NIGAM compilé
        ---------------------------------
        paramètres :
            signal : dt=1e-3, duration=5
            réponse : freq_coupure=500, n=2048
        sorties :
            delta ZPA : 1e-3
            delta max : 1e-2
        """

        S = Sampler(dt=1e-3, duration=5)
        sinus1 = sinewave(4, 10, **S)
        halfsine1 = halfsine(2, 50e-3, **S)

        SR = Sampler(freq_coupure=500, n=2048)

        SRO_1 = sinus1.SRO(SR.liste_freq, 0.05, method='NIGAM_C')
        SRO_2 = halfsine1.SRO(SR.liste_freq, 0.05, method='NIGAM_C')

        self.assertAlmostEqual(SRO_1[0.05][2].ZPV, 2, delta=1e-3)
        self.assertAlmostEqual(SRO_2[0.05][2].ZPV, 2, delta=1e-3)

        Q = 1/(2*0.05)
        self.assertAlmostEqual(SRO_1[0.05][2].max, 2*Q, delta=1e-2)
        self.assertAlmostEqual(SRO_2[0.05][2].max, 2*1.64716, delta=1e-2)
    
    def test_SRO_HARMO(self):
        """ 
        Test du SRO par méthode FFT 
        ---------------------------------
        paramètres :
            signal : dt=1e-3, duration=5
            réponse : freq_coupure=500, n=2048
        sorties :
            delta ZPA : 1e-3
            delta max : 2e-2
        """

        S = Sampler(dt=1e-3, duration=5)
        sinus1 = sinewave(4, 10, **S)
        halfsine1 = halfsine(2, 50e-3, **S)

        SR = Sampler(freq_coupure=500, n=2048)

        SRO_1 = sinus1.SRO(SR.liste_freq, 0.05, method='HARMO')
        SRO_2 = halfsine1.SRO(SR.liste_freq, 0.05, method='HARMO')

        self.assertAlmostEqual(SRO_1[0.05][2].ZPV, 2, delta=1e-3)
        self.assertAlmostEqual(SRO_2[0.05][2].ZPV, 2, delta=1e-3)

        Q = 1/(2*0.05)
        self.assertAlmostEqual(SRO_1[0.05][2].max, 2*Q, delta=2e-2)
        self.assertAlmostEqual(SRO_2[0.05][2].max, 2*1.64716, delta=2e-2)
    
    def test_SRO_KR(self):
        """ 
        Test du SRO par méthode de filtre second ordre Kelly-Richman 
        ---------------------------------
        paramètres :
            signal : freq_coupure=4000, duration=4
            réponse : freq_coupure=500, n=4096
        sorties :
            delta ZPA : 2e-2
            delta max : 0.4 # c'est assez mauvais !
        """

        S = Sampler(freq_coupure=4000, duration=4)
        sinus1 = sinewave(4, 10, **S)
        halfsine1 = halfsine(2, 50e-3, **S)

        SR = Sampler(freq_coupure=500, n=4096)

        SRO_1 = sinus1.SRO(SR.liste_freq, 0.05, method='Kelly-Richman')
        SRO_2 = halfsine1.SRO(SR.liste_freq, 0.05, method='Kelly-Richman')

        self.assertAlmostEqual(SRO_1[0.05][2].ZPV, 2, delta=2e-2)
        self.assertAlmostEqual(SRO_2[0.05][2].ZPV, 2, delta=2e-2)

        Q = 1/(2*0.05)
        self.assertAlmostEqual(SRO_1[0.05][2].max, 2*Q, delta=0.4)
        self.assertAlmostEqual(SRO_2[0.05][2].max, 2*1.64716, delta=0.4)
    
    def test_SRO_SW(self):
        """ 
        Test du SRO par méthode de filtre second ordre Smallwood 
        ---------------------------------
        paramètres :
            signal : dt=1e-3, duration=2
            réponse : freq_coupure=500, n=4096
        sorties :
            delta ZPA : 1e-3
            delta max : 0.4 # c'est assez mauvais !
        """

        S = Sampler(dt=1e-3, duration=2)
        sinus1 = sinewave(4, 10, **S)
        halfsine1 = halfsine(2, 50e-3, **S)

        SR = Sampler(freq_coupure=500, n=4096)

        SRO_1 = sinus1.SRO(SR.liste_freq, 0.05, method='Smallwood')
        SRO_2 = halfsine1.SRO(SR.liste_freq, 0.05, method='Smallwood')

        self.assertAlmostEqual(SRO_1[0.05][2].ZPV, 2, delta=1e-3)
        self.assertAlmostEqual(SRO_2[0.05][2].ZPV, 2, delta=1e-3)

        Q = 1/(2*0.05)
        self.assertAlmostEqual(SRO_1[0.05][2].max, 2*Q, delta=0.4)
        self.assertAlmostEqual(SRO_2[0.05][2].max, 2*1.64716, delta=0.4)

class Test_NIGAM(unittest.TestCase):
    """ Test de la méthode NIGAM """
    def test_NIGAM(self):
        """ 
        Test méthode de NIGAM 
        On vérifie que la réponse du système est bien amplifié du facteur de qualité donnée par l'amortissement
        """
        #définition du signal
        sinus2hz = sinewave(2, 2,**Sampler(freq_coupure=100, duration=30))
        #calcul de la réponse
        f0 = 2
        response = NIGAM(f0, 0.05, *sinus2hz.values)

        self.assertAlmostEqual(max(response[2,:]), 10, delta=4e-3, msg='Réponse accel max incorrect')
        self.assertAlmostEqual(min(response[2,:]), -10, delta=4e-3, msg='Réponse accel min incorrect')

        self.assertAlmostEqual(max(response[1,:]), 10/(2*np.pi*f0), delta=4e-3, msg='Réponse vitesse max incorrect')
        self.assertAlmostEqual(min(response[1,:]), -10/(2*np.pi*f0), delta=4e-3, msg='Réponse vitesse min incorrect')

        self.assertAlmostEqual(max(response[0,:]), 10/(2*np.pi*f0)**2, delta=4e-3, msg='Réponse depla max incorrect')
        self.assertAlmostEqual(min(response[0,:]), -10/(2*np.pi*f0)**2, delta=4e-3, msg='Réponse depla min incorrect')

class Test_TimeDerivative(unittest.TestCase):
    """ Test des fonctions de dérivation et d'intégration d'un signal temporel """
    def test_derivative_sinus(self):
        """ Test de la dérivation de signaux temporels"""
        #Génération d'un signal aléatoire au travers d'un système masse ressort
        S = Sampler(freq_coupure=8e3, duration=10)
        random_raw = sinewave(1, 10, **S)
        #définition masse-ressort
        f0 = 100
        Q = 10
        xi = 1/(2*Q)
        #passage du bruit blanc dans un système masse ressort
        input_signal_y = NIGAM(f0, xi, *random_raw.values)
        input_signal_y2 = lfilterResponse(f0, xi, *random_raw.values)

        input_signal_accel = TimeSignal(S.liste_temps, input_signal_y[2,:])
        input_signal_vitesse = TimeSignal(S.liste_temps, input_signal_y[1,:])
        input_signal_depla = TimeSignal(S.liste_temps, input_signal_y[0,:])

        input_signal_accel2 = TimeSignal(S.liste_temps, input_signal_y2[2,:])
        input_signal_depla2 = TimeSignal(S.liste_temps, input_signal_y2[0,:])

        #test des dérivations
        test_vitesse = input_signal_depla.derivative()
        test_accel = input_signal_vitesse.derivative() 
        test_accel.y += random_raw.y[:-1]
        test_accel2 = test_vitesse.derivative()
        test_accel2.y += random_raw.y[:-2]

        self.assertAlmostEqual(test_vitesse.max, input_signal_vitesse.max, delta=1e-3, msg='Réponse vitesse max incorrect')
        self.assertAlmostEqual(test_accel.max, input_signal_accel.max, delta=1e-3, msg='Réponse accel max incorrect')
        self.assertAlmostEqual(test_accel2.max, input_signal_accel.max, delta=1e-3, msg='Réponse accel max incorrect')

        if False:
            import matplotlib.pyplot as plt
            x_max = 0.1
            plt.subplot(311)
            plt.plot(*input_signal_depla.values, label='origine')
            plt.plot(*input_signal_depla2.values, label='origine2')
            plt.grid()
            plt.legend()
            plt.xlim(0,x_max)

            plt.subplot(312)
            plt.plot(*input_signal_vitesse.values, label='origine')
            plt.plot(*test_vitesse.values, label='derivation')
            plt.grid()
            plt.legend()
            plt.xlim(0,x_max)

            plt.subplot(313)
            plt.plot(*input_signal_accel.values, label='origine')
            plt.plot(*input_signal_accel2.values, label='origine2')
            plt.plot(*test_accel.values, label='derivation')
            plt.plot(*test_accel2.values, label='derivation2')
            plt.grid()
            plt.legend()
            plt.xlim(0,x_max)

            plt.show()

    def test_derivative_random(self):
        """ Test de la dérivation de signaux temporels"""
        #Génération d'un signal aléatoire au travers d'un système masse ressort
        S = Sampler(freq_coupure=8e3, duration=10)
        random_raw = random_signal(1, 1, 800, **S) # si la fréquence de filtre est trop élevé...erreur sur lfilter (méthode plus sensible)
        #définition masse-ressort
        f0 = 100
        Q = 10
        xi = 1/(2*Q)
        #passage du bruit blanc dans un système masse ressort
        input_signal_y = NIGAM(f0, xi, *random_raw.values)
        input_signal_y2 = lfilterResponse(f0, xi, *random_raw.values)

        input_signal_accel = TimeSignal(S.liste_temps, input_signal_y[2,:])
        input_signal_vitesse = TimeSignal(S.liste_temps, input_signal_y[1,:])
        input_signal_depla = TimeSignal(S.liste_temps, input_signal_y[0,:])

        input_signal_accel2 = TimeSignal(S.liste_temps, input_signal_y2[2,:])
        input_signal_depla2 = TimeSignal(S.liste_temps, input_signal_y2[0,:])

        #test des dérivations
        test_vitesse = input_signal_depla.derivative()
        test_accel = input_signal_vitesse.derivative() 
        temps_interp = S.liste_temps[:-1] + 0.5*(1/S.freq_echantillonnage)
        excitation_interp = random_raw.eval(temps_interp)
        test_accel.y += excitation_interp
        test_accel2 = test_vitesse.derivative()
        temps_interp = S.liste_temps[:-2] + 1*(1/S.freq_echantillonnage)
        test_accel2.y += random_raw.eval(temps_interp)

        self.assertAlmostEqual(test_vitesse.max, input_signal_vitesse.max, delta=1e-3, msg='Réponse vitesse max incorrect')
        self.assertAlmostEqual(test_accel.max, input_signal_accel.max, delta=5e-2, msg='Réponse accel max incorrect sur NIGAM')
        self.assertAlmostEqual(test_accel2.max, input_signal_accel.max, delta=5e-2, msg='Réponse accel max incorrect sur lfilter')

        if False:
            import matplotlib.pyplot as plt
            x_max = 0.1
            plt.subplot(311)
            plt.plot(*input_signal_depla.values, label='origine')
            plt.plot(*input_signal_depla2.values, label='origine2')
            plt.grid()
            plt.legend()
            plt.xlim(0,x_max)

            plt.subplot(312)
            plt.plot(*input_signal_vitesse.values, label='origine')
            plt.plot(*test_vitesse.values, label='derivation')
            plt.grid()
            plt.legend()
            plt.xlim(0,x_max)

            plt.subplot(313)
            plt.plot(*input_signal_accel.values, label='origine')
            plt.plot(*input_signal_accel2.values, label='origine2')
            plt.plot(*test_accel.values, label='derivation')
            plt.plot(*test_accel2.values, label='derivation2')
            plt.grid()
            plt.legend()
            plt.xlim(0,x_max)

            plt.show()

class Test_TimeIntegration(unittest.TestCase):
    """ Test des fonctions de dérivation et d'intégration d'un signal temporel """
    def test_integration_sinus(self):
            """ Test de l'intégration de signaux temporels"""
            #Génération d'un signal aléatoire au travers d'un système masse ressort
            S = Sampler(freq_coupure=8e3, duration=10)
            random_raw = sinewave(1, 10, **S)
            #définition masse-ressort
            f0 = 100
            Q = 10
            xi = 1/(2*Q)
            #passage du bruit blanc dans un système masse ressort
            input_signal_y = NIGAM(f0, xi, *random_raw.values)
            input_signal_y2 = lfilterResponse(f0, xi, *random_raw.values)

            input_signal_accel2 = TimeSignal(S.liste_temps, input_signal_y2[2,:])
            input_signal_depla2 = TimeSignal(S.liste_temps, input_signal_y2[0,:])

            input_signal_accel = TimeSignal(S.liste_temps, input_signal_y[2,:])
            input_signal_vitesse = TimeSignal(S.liste_temps, input_signal_y[1,:])
            input_signal_depla = TimeSignal(S.liste_temps, input_signal_y[0,:])

            #test des integrations
            accel_rela = TimeSignal(*input_signal_accel.values)
            accel_rela.y -= random_raw.y

            accel_rela2 = TimeSignal(*input_signal_accel2.values)
            accel_rela2.y -= random_raw.y

            test_vitesse = accel_rela2.integrate()
            test_vitesse.x += 0.5*(1/S.freq_echantillonnage)
            test_depla = input_signal_vitesse.integrate()
            #test_depla2 = test_vitesse.integrate()
            
            test_accel = input_signal_vitesse.derivative() 

            self.assertAlmostEqual(test_vitesse.max, input_signal_vitesse.max, delta=1e-3, msg='Réponse vitesse max incorrect')
            #self.assertAlmostEqual(test_accel.max, accel_rela2.max, delta=1e-3, msg='Réponse accel max incorrect')
            #self.assertAlmostEqual(test_accel2.max, input_signal_accel.max, delta=1e-3, msg='Réponse accel max incorrect')

            if False:
                import matplotlib.pyplot as plt
                x_max = 0.1
                plt.subplot(311)
                plt.plot(*input_signal_depla.values, label='origine')
                plt.plot(*input_signal_depla2.values, label='origine2')
                plt.plot(*test_depla.values, label='integrate')
                #plt.plot(*test_depla2.values, label='interate2')
                plt.grid()
                plt.legend()
                plt.xlim(0,x_max)

                plt.subplot(312)
                plt.plot(*input_signal_vitesse.values, label='origine')
                plt.plot(*test_vitesse.values, label='integrale')
                plt.grid()
                plt.legend()
                plt.xlim(0,x_max)

                plt.subplot(313)
                plt.plot(*accel_rela.values, label='accel relative')
                plt.plot(*accel_rela2.values, label='accel relative2')
                plt.plot(*test_accel.values, label='test_accel')
                plt.grid()
                plt.legend()
                plt.xlim(0,x_max)

                plt.show()

    def test_integration_random(self):
        """ Test de la dérivation de signaux temporels"""
        #Génération d'un signal aléatoire au travers d'un système masse ressort
        S = Sampler(freq_coupure=8e3, duration=10)
        random_raw = random_signal(1, 1, 2000, **S)
        #définition masse-ressort
        f0 = 100
        Q = 10
        xi = 1/(2*Q)
        #passage du bruit blanc dans un système masse ressort
        input_signal_y = NIGAM(f0, xi, *random_raw.values)
        input_signal_y2 = lfilterResponse(f0, xi, *random_raw.values)

        input_signal_accel2 = TimeSignal(S.liste_temps, input_signal_y2[2,:])
        input_signal_depla2 = TimeSignal(S.liste_temps, input_signal_y2[0,:])

        input_signal_accel = TimeSignal(S.liste_temps, input_signal_y[2,:])
        input_signal_vitesse = TimeSignal(S.liste_temps, input_signal_y[1,:])
        input_signal_depla = TimeSignal(S.liste_temps, input_signal_y[0,:])

        #test des integrations
        accel_rela = TimeSignal(*input_signal_accel.values)
        accel_rela.y -= random_raw.y

        accel_rela2 = TimeSignal(*input_signal_accel2.values)
        accel_rela2.y -= random_raw.y

        test_vitesse = accel_rela2.integrate()
        test_vitesse.x += 0.5*(1/S.freq_echantillonnage)
        test_depla = input_signal_vitesse.integrate()
        #test_depla2 = test_vitesse.integrate()
        
        test_accel = input_signal_vitesse.derivative() 

        self.assertAlmostEqual(test_vitesse.max, input_signal_vitesse.max, delta=1e-3, msg='Réponse vitesse max incorrect')
        #self.assertAlmostEqual(test_accel.max, accel_rela2.max, delta=1e-3, msg='Réponse accel max incorrect')
        #self.assertAlmostEqual(test_accel2.max, input_signal_accel.max, delta=1e-3, msg='Réponse accel max incorrect')

        if False:
                import matplotlib.pyplot as plt
                x_max = 0.1
                plt.subplot(311)
                plt.plot(*input_signal_depla.values, label='origine')
                plt.plot(*input_signal_depla2.values, label='origine2')
                plt.plot(*test_depla.values, label='integrate')
                #plt.plot(*test_depla2.values, label='interate2')
                plt.grid()
                plt.legend()
                plt.xlim(0,x_max)

                plt.subplot(312)
                plt.plot(*input_signal_vitesse.values, label='origine')
                plt.plot(*test_vitesse.values, label='integrale')
                plt.grid()
                plt.legend()
                plt.xlim(0,x_max)

                plt.subplot(313)
                plt.plot(*accel_rela.values, label='accel relative')
                plt.plot(*accel_rela2.values, label='accel relative2')
                plt.plot(*test_accel.values, label='test_accel')
                plt.grid()
                plt.legend()
                plt.xlim(0,x_max)

                plt.show()

class Test_RespFilter(unittest.TestCase):
    """ Test de la méthode par filtre discret """
    def test_lfilterResp(self):
        """ 
        Test méthode de réponse par filtre discret par la méthode Smallwood
        On vérifie que la réponse du système est bien amplifié du facteur de qualité donnée par l'amortissement
        """
        #définition du signal
        sinus2hz = sinewave(2, 2,**Sampler(freq_coupure=500, duration=30))
        #calcul de la réponse
        f0 = 2
        response = lfilterResponse(f0, 0.05, *sinus2hz.values)

        self.assertAlmostEqual(max(response[2,:]), 10, delta=5e-2, msg='Réponse accel max incorrect')
        self.assertAlmostEqual(min(response[2,:]), -10, delta=5e-2, msg='Réponse accel min incorrect')

        #self.assertAlmostEqual(max(response[1,:]), 10/(2*np.pi*f0), delta=4e-3, msg='Réponse vitesse max incorrect')
        #self.assertAlmostEqual(min(response[1,:]), -10/(2*np.pi*f0), delta=4e-3, msg='Réponse vitesse min incorrect')

        self.assertAlmostEqual(max(response[0,:]), 10/(2*np.pi*f0)**2, delta=4e-3, msg='Réponse depla max incorrect')
        self.assertAlmostEqual(min(response[0,:]), -10/(2*np.pi*f0)**2, delta=4e-3, msg='Réponse depla min incorrect')
        
class Test_PsdSpectrum(unittest.TestCase):
    """ Test des fonctions spécifique PsdSpectrum """ 
    def test_psdrms(self):
        """ Calcul de la valeur RMS d'un spectre dsp """
        x = np.array([0, 10,   10,  110, 110, 500])
        y = np.array([0,  0, 0.01, 0.01,   0,   0])
        dsp1 = PsdSpectrum(x,y)
        self.assertEqual(dsp1.rms, 100*0.01)
    
    def test_ERS01(self):
        """ 
        Test de la réponse extreme d'une DSP
        Lalanne : Exemple 2.3
        Test de la réponse à 1h d'une DSP qui passe dans un filtre.
        """
        x = np.array([100,  300, 
                    300,  600,
                    600, 1000 ])
        y = np.array([5,  5,
                      10, 10,
                      2,  2])
        dsp1 = PsdSpectrum(x,y)
        f0 = np.linspace(5, 1500,500)
        ers1 = dsp1.ERS(f0, 1/(2*10), 3600)
        self.assertAlmostEqual(ers1.ZPV, 429.2337, delta=1e-3)
        self.assertAlmostEqual(ers1.max, 1480.73073, delta=1e-3)

    def test_ERS02(self):
        """ 
        Test de la réponse RMS d'une DSP
        Lalanne : Exemple 2.4
        """
        x = np.array([200,  1000,])
        y = np.array([1,  1,])
        dsp1 = PsdSpectrum(x,y)
        f0 = np.linspace(1, 10000, 2000)
        ers = []
        ers.append(dsp1.SRO_RMS(f0, 0.01, 3))
        self.assertAlmostEqual(ers[-1].max, 797.8171, delta=1e-3)
        ers.append(dsp1.SRO_RMS(f0, 0.05, 3))
        self.assertAlmostEqual(ers[-1].max, 336.5936, delta=1e-3)
        ers.append(dsp1.SRO_RMS(f0, 0.1, 3))
        self.assertAlmostEqual(ers[-1].max, 228.7204, delta=1e-3)
        ers.append(dsp1.SRO_RMS(f0, 0.2, 3))
        self.assertAlmostEqual(ers[-1].max, 153.9383, delta=1e-3)
        ers.append(dsp1.SRO_RMS(f0, 0.3, 3))
        self.assertAlmostEqual(ers[-1].max, 122.0878, delta=1e-3)
        for sro in ers:
            #print(f"{sro.max=} {sro.ZPV=}")
            self.assertAlmostEqual(sro.ZPV, 3*dsp1.rms, delta=0.5)
        #import matplotlib.pyplot as plt
        #for sro in ers:
        #    plt.plot(*sro.values)
        #plt.show()


if __name__ == '__main__':
    unittest.main()
