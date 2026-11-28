"""Hann periodogram with power normalization and interpolated band edges."""
from dataclasses import dataclass
import numpy as np
from scipy.signal import detrend

@dataclass(frozen=True)
class Config:
    center_min_hz:float=.01
    center_max_hz:float=.50
    center_step_hz:float=.01
    band_width_hz:float=.01
    sampling_hz:float=100.
    zero_padding_factor:int=16
    gap_factor:float=1.5

    def centers(self):
        vals=[self.center_min_hz,self.center_max_hz,self.center_step_hz,self.band_width_hz,self.sampling_hz,self.gap_factor]
        if not np.isfinite(vals).all() or self.center_step_hz<=0 or self.band_width_hz<=0 or self.sampling_hz<=0:
            raise ValueError('Invalid band or sampling configuration')
        if self.center_max_hz<self.center_min_hz or self.center_min_hz-self.band_width_hz/2<0:
            raise ValueError('Band outside nonnegative frequencies')
        if self.center_max_hz+self.band_width_hz/2>self.sampling_hz/2:raise ValueError('Band exceeds Nyquist')
        if not isinstance(self.zero_padding_factor,int) or self.zero_padding_factor<1 or self.gap_factor<=1:
            raise ValueError('Invalid padding or gap configuration')
        count=(self.center_max_hz-self.center_min_hz)/self.center_step_hz
        if not np.isclose(count,round(count),atol=1e-8):raise ValueError('Center range must be a whole number of steps')
        return self.center_min_hz+np.arange(round(count)+1)*self.center_step_hz

def valid_runs(t,y,gap_factor=1.5):
    """Split at missing values or missing samples; never interpolate over a gap."""
    t,y=np.asarray(t,float),np.asarray(y,float)
    valid=np.isfinite(t)&np.isfinite(y)
    index=np.flatnonzero(valid)
    if len(index)<4:return []
    dt=np.diff(t[index])
    if np.any(dt<=0):raise ValueError('Timestamps must increase')
    step=float(np.median(dt))
    splits=np.flatnonzero((np.diff(index)>1)|(dt>gap_factor*step))+1
    return [(t[i[0]],t[i[-1]]+step) for i in np.split(index,splits) if len(i)>=4]

def common_runs(series,limits,gap_factor=1.5):
    runs=[tuple(limits)]
    for t,y in series:
        candidates=valid_runs(t,y,gap_factor)
        runs=[(max(a,c),min(b,d)) for a,b in runs for c,d in candidates if min(b,d)>max(a,c)]
    return runs

def uniform_window(t,y,start,end,fs,gap_factor=1.5):
    t,y=np.asarray(t,float),np.asarray(y,float)
    n=round((end-start)*fs)
    if n<4 or not np.isclose(n/fs,end-start,atol=1e-8):raise ValueError('Window must contain an integer number of samples')
    grid=start+np.arange(n)/fs
    runs=valid_runs(t,y,gap_factor)
    if not any(a<=start+1e-8 and b>=end-1e-8 for a,b in runs):raise ValueError('Requested window has a gap or insufficient coverage')
    # Include the neighbouring samples for interpolation at the window boundaries.
    finite=np.isfinite(t)&np.isfinite(y);tt=t[finite];yy=y[finite]
    if grid[0]<tt[0]-1e-8 or grid[-1]>tt[-1]+1e-8:raise ValueError('Extrapolation is not allowed')
    local=(tt>=start-2/fs)&(tt<=end+2/fs)
    source_dt=np.diff(tt[local]);source_fs=1/np.median(source_dt)
    return grid,np.interp(grid,tt,yy),dict(source_sampling_hz=float(source_fs),source_max_step_s=float(max(source_dt)),resampling='linear to uniform stimulus-time grid; no interpolation across missing samples')

def periodogram(y,fs,padding_factor=16):
    y=np.asarray(y,float)
    if y.ndim!=1 or len(y)<4 or not np.isfinite(y).all() or not np.isfinite(fs) or fs<=0:raise ValueError('Invalid time series')
    if not isinstance(padding_factor,int) or padding_factor<1:raise ValueError('Padding must be a positive integer')
    n=len(y);nfft=n*padding_factor
    z=detrend(y,type='linear')
    window=.5-.5*np.cos(2*np.pi*np.arange(n)/n) # periodic Hann
    energy=float(window@window)
    transform=np.fft.rfft(z*window,n=nfft)
    psd=abs(transform)**2/(fs*energy)
    if nfft%2==0:psd[1:-1]*=2
    else:psd[1:]*=2
    f=np.fft.rfftfreq(nfft,1/fs)
    info=dict(samples=n,n_fft=nfft,sampling_hz=fs,duration_s=n/fs,
        unpadded_df_hz=fs/n,fft_df_hz=fs/nfft,zero_padding_factor=padding_factor,
        window='periodic Hann',window_power_mean=energy/n,
        hann_enbw_hz=fs*energy/float(window.sum())**2,
        full_psd_discrete_power=float(psd.sum()*fs/nfft),
        window_weighted_mean_square=float(np.sum((z*window)**2)/energy),
        detrending='mean and linear trend only; no excitation regression or notch removal')
    return f,psd,z,info

def integrate_band(f,psd,lo,hi):
    """Piecewise-linear PSD integral, including interpolated exact band edges."""
    f,psd=np.asarray(f,float),np.asarray(psd,float)
    if lo<0 or hi<=lo or lo<f[0]-1e-12 or hi>f[-1]+1e-12:raise ValueError('Invalid integration range')
    interior=(f>lo)&(f<hi)
    xx=np.r_[lo,f[interior],hi]
    yy=np.r_[np.interp(lo,f,psd),psd[interior],np.interp(hi,f,psd)]
    return float(np.trapezoid(yy,xx))

def bands(f,psd,config):
    return [dict(band_lower_hz=float(c-config.band_width_hz/2),band_center_hz=float(c),
        band_upper_hz=float(c+config.band_width_hz/2),
        band_power=integrate_band(f,psd,c-config.band_width_hz/2,c+config.band_width_hz/2)) for c in config.centers()]

def sine_validation(fs=100.,duration=60.,amplitude=.007,frequency=.2,padding_factor=16):
    t=np.arange(round(fs*duration))/fs
    f,p,_,info=periodogram(amplitude*np.sin(2*np.pi*frequency*t+.73),fs,padding_factor)
    measured=integrate_band(f,p,.1,.3);theory=amplitude**2/2
    return dict(amplitude=amplitude,frequency_hz=frequency,duration_s=duration,
        integration_lower_hz=.1,integration_upper_hz=.3,expected_power=theory,
        measured_power=measured,relative_error=abs(measured/theory-1),
        parseval_relative_error=abs(info['full_psd_discrete_power']/info['window_weighted_mean_square']-1))
