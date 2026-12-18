from __future__ import annotations
import json
from pathlib import Path
import pyarrow.parquet as pq
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, sosfiltfilt, welch

def lowpass_filter(values: np.ndarray, cutoff_hz: float, fs: float, order: int = 2) -> np.ndarray:
    """Return a low-pass filtered signal."""
    x = pd.Series(np.asarray(values, dtype=float)).interpolate(limit_direction="both").to_numpy()
    if len(x) < 16 or not np.isfinite(x).all():
        return x

    nyquist = 0.5 * fs
    normalized_cutoff = cutoff_hz / nyquist
    if not 0 < normalized_cutoff < 1:
        raise ValueError(f"Low-pass cutoff must be between 0 and Nyquist ({nyquist:.4g} Hz).")

    b, a = butter(order, normalized_cutoff, btype="low")
    pad_length = 3 * max(len(a), len(b))
    return filtfilt(b, a, x) if len(x) > pad_length else x



def tailbeat_for_window(window, sampling_rate_hz, band=(0.2, 3.0)):
    acc = window[["accX_rot", "accY_rot", "accZ_rot"]].apply(pd.to_numeric, errors="coerce").dropna().to_numpy()
    if len(acc) < sampling_rate_hz * 10:
        return pd.Series({"tbf_hz": np.nan, "tailbeat_amplitude": np.nan})
    magnitude = np.sqrt((acc ** 2).sum(axis=1))
    magnitude -= pd.Series(magnitude).rolling(int(sampling_rate_hz * 2), center=True, min_periods=1).median().to_numpy()
    sos = butter(3, band, btype="bandpass", fs=sampling_rate_hz, output="sos")
    signal = sosfiltfilt(sos, magnitude)
    frequencies, power = welch(signal, fs=sampling_rate_hz, nperseg=min(len(signal), int(sampling_rate_hz * 10)))
    valid = (frequencies >= band[0]) & (frequencies <= band[1])
    if not valid.any():
        return pd.Series({"tbf_hz": np.nan, "tailbeat_amplitude": np.nan})
    tbf = frequencies[valid][np.argmax(power[valid])]
    return pd.Series({"tbf_hz": float(tbf), "tailbeat_amplitude": float(np.sqrt(np.mean(signal ** 2)))})



BASE_ORIENTATIONS={1:(0,0,0),
                   2:(180,0,0),
                   3:(90,0,0),
                   4:(-90,0,0),
                   5:(0,-90,0),
                   6:(0,90,0)}
def _euler_matrix(roll,pitch,yaw):
    r,p,y=np.deg2rad([roll,pitch,yaw]);
    cr,sr=np.cos(r),np.sin(r);
    cp,sp=np.cos(p),np.sin(p);
    cy,sy=np.cos(y),np.sin(y)
    return np.array([[cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr],[sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr],[-sp,cp*sr,cp*cr]],dtype="float32")

def orientation_matrix(position,roll=0,pitch=0,yaw=0):
    br,bp,by=BASE_ORIENTATIONS[int(position)]
    return _euler_matrix(roll,pitch,yaw)@_euler_matrix(br,bp,by)


def apply_sensor_orientation(df,position,roll=0,pitch=0,yaw=0):
    """ROTATES ACC AND MAG COLUMNS"""
    R=orientation_matrix(position,roll,pitch,yaw)
    for prefix in ("acc","mag"):
        cols=[f"{prefix}{a}" for a in "XYZ"]
        if not all(c in df.columns for c in cols): continue
        values=df[cols].to_numpy(dtype="float32",copy=False);
        rotated=np.full(values.shape,np.nan,dtype="float32");
        valid=np.isfinite(values).all(axis=1);
        rotated[valid]=values[valid]@R.T
        df[[f"{prefix}{a}_rot" for a in "XYZ"]]=rotated
    return df

def add_row_level_metrics(df,
                          sample_hz=25, # default sampling rate 25Hz
                          static_seconds=2): # rolling window for calculating static acceleration
    acc=[f"acc{a}_rot" for a in "XYZ"]
    if not all(c in df.columns for c in acc): raise ValueError("Rotated accelerometer columns are missing.")
    window=max(2,int(round(sample_hz*static_seconds)));
    static=df[acc].rolling(window=window,center=True,min_periods=max(1,window//2)).mean().astype("float32");
    dynamic=(df[acc]-static).astype("float32")
    for a in "XYZ":
        df[f"acc{a}_static"]=static[f"acc{a}_rot"]
        df[f"acc{a}_dyn"]=dynamic[f"acc{a}_rot"]
    valid=dynamic.notna().all(axis=1);
    df["ODBA"]=dynamic.abs().sum(axis=1).astype("float32");
    df["VeDBA"]=np.sqrt((dynamic**2).sum(axis=1)).astype("float32");
    df.loc[~valid,["ODBA","VeDBA"]]=np.nan
    ax,ay,az=[static[f"acc{a}_rot"] for a in "XYZ"];
    df["roll"]=np.degrees(np.arctan2(ay,az)).astype("float32");
    df["pitch"]=np.degrees(np.arctan2(-ax,np.sqrt(ay**2+az**2))).astype("float32")
    mag=[f"mag{a}_rot" for a in "XYZ"]
    if all(c in df.columns for c in mag):
        mx,my,mz=[df[f"mag{a}_rot"] for a in "XYZ"];
        df["heading_mag"]=((np.degrees(np.arctan2(my,mx))+360)%360).astype("float32");
        r=np.deg2rad(df["roll"]);
        p=np.deg2rad(df["pitch"]);
        xh=mx*np.cos(p)+mz*np.sin(p);
        yh=mx*np.sin(r)*np.sin(p)+my*np.cos(r)-mz*np.sin(r)*np.cos(p);
        df["heading_tilt"]=((np.degrees(np.arctan2(yh,xh))+360)%360).astype("float32")
    #depth=df.loc[df["Depth"].notna(),"Depth"]
    df["5s_depth_change"]=df['Depth'].diff(sample_hz*5)*(-1) # so positive is going up
    return df