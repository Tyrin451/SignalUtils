import unittest

from signalutils.samplers import Sampler
from signalutils.generators import sinewave, halfsine, sawtooth

from math import sqrt

class Test_Generator(unittest.TestCase):

    def test_sinewave(self):
        """Test du sinus harmonique"""

        #Création du sinus amplitude 2, frequence 10Hz
        sinus1 = sinewave(amplitude=2, frequency=10, **Sampler(dt=1e-3, duration=1))

        self.assertEqual(sinus1.max, 1.)
        self.assertEqual(sinus1.min, -1.)
        self.assertAlmostEqual(sinus1.rms, 1./sqrt(2), delta=1e-4)

        self.assertAlmostEqual(sinus1.eval(1/10), 0.)
    
    def test_halfsine(self):
        """Test du demi-sinus"""

        #Création du sinus amplitude 2, frequence 10Hz
        halfsinus1 = halfsine(amplitude=2, T=12e-3, **Sampler(dt=1e-3, duration=1))

        self.assertEqual(halfsinus1.max, 2.)
        self.assertEqual(halfsinus1.min, 0.)
        
        self.assertAlmostEqual(halfsinus1.eval(6e-3), 2.)

    def test_sawtooth(self):
        """Test du dent de scie"""

        #Création du sinus amplitude 2, frequence 10Hz
        sawtooth1 = sawtooth(amplitude=2, T=100e-3, **Sampler(dt=1e-3, duration=1))

        self.assertEqual(sawtooth1.max, 2.)
        self.assertEqual(sawtooth1.min, 0.)
        
        self.assertAlmostEqual(sawtooth1.eval(100e-3), 2.)

if __name__ == '__main__':
    unittest.main()
        