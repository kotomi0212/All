import unittest
import numpy as np
from scipy.signal import periodogram as scipy_periodogram
from band_power import Config,periodogram,integrate_band,bands,uniform_window,common_runs,sine_validation

class BandPowerTests(unittest.TestCase):
    def test_reference_periodogram_and_parseval_even_odd(self):
        rng=np.random.default_rng(19)
        for n in [5999,6000]:
            y=rng.normal(size=n)+.001*np.arange(n)
            f,p,z,m=periodogram(y,100,3)
            ff,pp=scipy_periodogram(y,fs=100,window='hann',detrend='linear',nfft=n*3,scaling='density',return_onesided=True)
            np.testing.assert_allclose(f,ff)
            np.testing.assert_allclose(p,pp,rtol=2e-11,atol=1e-14)
            self.assertAlmostEqual(m['full_psd_discrete_power'],m['window_weighted_mean_square'],places=12)

    def test_known_sine_power_with_padding_and_without(self):
        for padding in [1,16]:
            v=sine_validation(padding_factor=padding)
            self.assertLess(v['relative_error'],.002)
            self.assertLess(v['parseval_relative_error'],1e-12)

    def test_interpolated_edges_exact_linear_integral(self):
        f=np.arange(0,1.01,.1);p=2*f+1
        lo,hi=.015,.025
        self.assertAlmostEqual(integrate_band(f,p,lo,hi),(hi**2+hi)-(lo**2+lo),places=14)

    def test_default_bands_and_rms_units_metadata_inputs(self):
        c=Config();centers=c.centers()
        self.assertEqual(len(centers),50)
        r=bands(np.array([0.,1.]),np.array([1.,1.]),c)
        self.assertAlmostEqual(r[1]['band_lower_hz'],.015)
        self.assertAlmostEqual(r[1]['band_upper_hz'],.025)
        for row in r:self.assertAlmostEqual(row['band_power'],.01,places=13)

    def test_no_excitation_component_removed(self):
        t=np.arange(6000)/100;y=5+.1*t+.007*np.sin(2*np.pi*.2*t)
        _,_,z,_=periodogram(y,100)
        coef=np.linalg.lstsq(np.c_[np.sin(2*np.pi*.2*t),np.cos(2*np.pi*.2*t)],z,rcond=None)[0]
        # Separate detrending can slightly attenuate a finite-record sinusoid.
        self.assertGreater(np.hypot(*coef),.0069)
        self.assertLess(abs(z.mean()),1e-12)

    def test_padding_does_not_change_unpadded_resolution(self):
        y=np.sin(np.arange(6000)*.03)
        _,_,_,a=periodogram(y,100,1);_,_,_,b=periodogram(y,100,16)
        self.assertEqual(a['unpadded_df_hz'],b['unpadded_df_hz'])
        self.assertAlmostEqual(b['unpadded_df_hz'],1/60)
        self.assertAlmostEqual(b['fft_df_hz'],1/960)
        self.assertAlmostEqual(b['hann_enbw_hz'],1.5/60)

    def test_missing_samples_and_nan_are_not_bridged(self):
        t=np.arange(10000)/100;y=np.ones(len(t))
        y[5000]=np.nan
        with self.assertRaisesRegex(ValueError,'gap'):uniform_window(t,y,30,90,100)
        runs=common_runs([(t,y)],(10,90))
        self.assertEqual(len(runs),2)
        keep=np.arange(len(t))!=5000
        with self.assertRaisesRegex(ValueError,'gap'):uniform_window(t[keep],np.ones(keep.sum()),30,90,100)

    def test_uniform_window_resamples_small_jitter(self):
        t=np.arange(10002)/100-.01;t[1:-1]+=.0001*np.sin(np.arange(10000))
        grid,y,info=uniform_window(t,2*t,30,90,100)
        self.assertEqual(len(grid),6000)
        np.testing.assert_allclose(y,2*grid,atol=1e-12)
        self.assertLess(info['source_max_step_s'],.011)

    def test_invalid_config(self):
        for c in [Config(band_width_hz=-1),Config(center_min_hz=0),Config(zero_padding_factor=0),Config(center_max_hz=100)]:
            with self.assertRaises(ValueError):c.centers()

if __name__=='__main__':unittest.main()
