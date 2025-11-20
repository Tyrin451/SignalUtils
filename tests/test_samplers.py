import unittest
from numpy.testing import assert_array_equal
import numpy as np

from signalutils.samplers import Sampler

class Test_Sampler(unittest.TestCase):

    def test_sampler_dt(self):
        """Test du dt"""
        sampler_1 = Sampler(dt = 1e-3, duration = 1)
        self.assertEqual(sampler_1['dt'], 1e-3)
    
    def test_sampler_freqcoupure(self):
        """Test du freq_coupure"""
        sampler_1 = Sampler(freq_coupure = 200, duration = 1)
        self.assertEqual(sampler_1['freq_coupure'], 200)

    def test_sampler_duration(self):
        """Test de la durée"""
        sampler_1 = Sampler(freq_coupure = 200, duration = 1)
        self.assertEqual(sampler_1['duration'], 1)

    def test_sampler_n(self):
        """Test du n"""
        sampler_1 = Sampler(freq_coupure = 200, n = 1024)
        self.assertEqual(sampler_1['n'], 1024)
        self.assertEqual(len(sampler_1['liste_temps']), 1024)
        self.assertEqual(len(sampler_1['liste_freq2']), 1024)


    def test_sampler_equiv(self):
        """
        Ce cas test vérifie la création de l'échantillonnage
        """

        #Génération de 4 échantillonnages similaires

        #Test argument dt et duration
        sampler_1 = Sampler(dt = 1e-3, duration = 1)
        #Test argument dt et n
        sampler_2 = Sampler(dt = 1e-3, n = 1000)
        #Test argument freq_coupure et duration
        sampler_3 = Sampler(freq_coupure = 500, duration = 1)
        #Test argument freq_coupure et n
        sampler_4 = Sampler(freq_coupure = 500, n = 1000)

        parameters = sampler_1.keys()
        
        for param in parameters:
            if isinstance(sampler_1[param], (int,float)):
                self.assertEqual(sampler_1[param], sampler_2[param])
                self.assertEqual(sampler_1[param], sampler_3[param])
                self.assertEqual(sampler_1[param], sampler_4[param])
            elif isinstance(sampler_1[param], list):
                self.assertSequenceEqual(sampler_1[param], sampler_2[param])
                self.assertSequenceEqual(sampler_1[param], sampler_3[param])
                self.assertSequenceEqual(sampler_1[param], sampler_4[param])
            elif isinstance(sampler_1[param], np.ndarray):
                assert_array_equal(sampler_1[param], sampler_2[param])
                assert_array_equal(sampler_1[param], sampler_3[param])
                assert_array_equal(sampler_1[param], sampler_4[param])
            else:
                pass
    
    def test_sampler_liste_temps(self):
        """
        Ce cas test vérifie la création de la liste de temps
        """

        dt = 1e-3
        sampler_1s = Sampler(dt = dt, duration = 1)
        sampler_3s = Sampler(dt = dt, duration = 3)
        sampler_11s = Sampler(dt = dt, duration = 11)

        param = 'liste_temps'
        #la durée du signal est adapté, en fait le n correspond au nombre de d'intervalle et pas au nombre de point
        self.assertEqual(sampler_1s[param][-1], 1. - dt)
        self.assertEqual(sampler_3s[param][-1], 3. - dt)
        self.assertEqual(sampler_11s[param][-1], 11. - dt)

    def test_sampler_liste_freq(self):
        """
        Ce cas test vérifie la création de la liste de fréquence
        """

        sampler_500hz = Sampler(freq_coupure = 500, n = 1024)
        sampler_750hz = Sampler(freq_coupure = 750, n = 1024)
        sampler_800hz = Sampler(freq_coupure = 800, n = 1024)

        param = 'liste_freq'
        self.assertAlmostEqual(sampler_500hz[param][-1], 500-sampler_500hz[param][0], delta=1e-3)
        self.assertAlmostEqual(sampler_750hz[param][-1], 750-sampler_750hz[param][0], delta=1e-3)
        self.assertAlmostEqual(sampler_800hz[param][-1], 800-sampler_800hz[param][0], delta=1e-3)    

if __name__ == '__main__':
    unittest.main()