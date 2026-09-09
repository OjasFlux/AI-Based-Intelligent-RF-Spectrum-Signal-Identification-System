import os
import time
from datetime import datetime
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="AI Based RF Spectrum Signal Identification System", page_icon="📡", layout="wide", initial_sidebar_state="collapsed")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "data", "processed")
MODEL_CANDIDATES = [
    os.path.join(ROOT, "saved_models", "best_improved_cnn_classifier.keras"),
    os.path.join(ROOT, "models", "best_cnn_modulation_classifier.keras"),
    os.path.join(ROOT, "models", "cnn_modulation_classifier.keras"),
]

st.markdown("""
<style>
.stApp{background:#050d12;color:#e8eef2}.block-container{max-width:1600px;padding:.25rem .55rem .35rem}.main .block-container{padding-top:.2rem}
#MainMenu,header,footer{visibility:hidden}.dashboard-title{text-align:center;font-size:29px;font-weight:800;margin:4px 0 8px;color:#f3f5f6}
.panel{background:linear-gradient(145deg,#0a171e,#081219);border:1px solid #075a75;border-radius:5px;padding:7px;margin-bottom:8px;box-shadow:inset 0 0 18px #00a7d00b}
.panel-title{text-align:center;color:#00d9ff;font-weight:800;font-size:17px;margin:0 0 7px}.box{background:#0e1c24;border:1px solid #1b3945;border-radius:4px;padding:7px;margin:4px 0}.row{display:flex;justify-content:space-between;margin:7px 0;font-size:14px}.val{color:#edf2f4}.green{color:#50ed2b}.prediction{text-align:center;color:#50ed2b;font-size:31px;font-weight:800}.label{text-align:center;font-size:13px}.confidence{text-align:center;color:#50ed2b;font-size:31px;font-weight:800}.prob{display:grid;grid-template-columns:50px 1fr 55px;gap:5px;align-items:center;margin:4px 0;font-size:12px}.pname{color:#4deb2c}.track{height:7px;background:#1d343e}.fill{height:100%;background:#52d933}.pct{text-align:right}.recent{display:grid;grid-template-columns:65px 1fr 55px;gap:5px;margin:6px 0;font-size:12px}.rmod{color:#50ed2b;font-weight:600}.logs{background:#081820;border:1px solid #193944;border-radius:3px;padding:7px;min-height:70px;font:12px/1.45 Consolas,monospace;color:#e4e9eb}
div[data-testid="column"]{padding-left:4px;padding-right:4px}div[data-testid="stButton"]>button{width:100%;background:linear-gradient(#e91a18,#b80808);color:#fff;border:1px solid #ff4037;border-radius:3px;font-weight:800;min-height:38px}
.stSelectbox>div>div,.stNumberInput>div>div>input{background:#101c23;color:#fff;border-color:#304650}
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def get_model():
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")
    for p in MODEL_CANDIDATES:
        if os.path.exists(p): return tf.keras.models.load_model(p), p
    return None, None

@st.cache_data(show_spinner=False)
def get_data():
    files=["X_test.npy","y_test.npy","snr_test.npy","modulation_classes.npy"]
    if not all(os.path.exists(os.path.join(DATA,f)) for f in files): return None
    return tuple(np.load(os.path.join(DATA,f),allow_pickle=True) for f in files)

def iq_parts(x):
    x=np.asarray(x)
    if x.ndim!=2: raise ValueError(f"Unsupported signal shape: {x.shape}")
    if x.shape[0]==2: i,q=x[0],x[1]
    elif x.shape[1]==2: i,q=x[:,0],x[:,1]
    else: raise ValueError(f"Expected (2,N) or (N,2), got {x.shape}")
    return i.astype(np.float32),q.astype(np.float32),i.astype(np.float32)+1j*q.astype(np.float32)

def make_input(sig,model):
    s=model.input_shape[0] if isinstance(model.input_shape,list) else model.input_shape
    i,q=np.real(sig).astype(np.float32),np.imag(sig).astype(np.float32)
    if len(s)==4:
        a=np.stack([i,q],axis=0 if s[1]==2 else 1)[None,...,None]
    elif len(s)==3:
        a=np.stack([i,q],axis=0 if s[1]==2 else 1)[None,...]
    else: a=sig[None,...]
    return a

def predict(sig,model,classes):
    t=time.perf_counter(); out=model.predict(make_input(sig,model),verbose=0)[0]
    out=np.asarray(out,dtype=np.float32)
    if out.min()<0 or out.max()>1 or not np.isclose(out.sum(),1,atol=1e-3):
        e=np.exp(out-out.max());out=e/e.sum()
    return str(classes[int(out.argmax())]),float(out.max()),out,(time.perf_counter()-t)*1000

def time_fig(i,q):
    n=min(500,len(i));fig,ax=plt.subplots(figsize=(7,2.65));t=np.linspace(0,5,n)
    ax.plot(t,i[:n],lw=.8,label="I (In-phase)");ax.plot(t,q[:n],lw=.8,label="Q (Quadrature)")
    ax.set(xlim=(0,5),ylim=(-1.05,1.05),xlabel="Time (ms)",ylabel="Amplitude");ax.grid(alpha=.18);ax.legend(fontsize=8);fig.tight_layout();return fig

def fft_fig(sig,fs,fc):
    n=len(sig);w=np.hanning(n);z=np.fft.fftshift(np.fft.fft(sig*w));f=np.fft.fftshift(np.fft.fftfreq(n,1/fs));p=20*np.log10(np.maximum(abs(z)/max(n,1),1e-10))
    fig,ax=plt.subplots(figsize=(7,2.65));ax.plot((fc+f)/1e9,p,lw=.85);ax.set(xlim=((fc-fs/2)/1e9,(fc+fs/2)/1e9),ylim=(-100,0),xlabel="Frequency (GHz)",ylabel="Power (dB)");ax.grid(alpha=.18);fig.tight_layout();return fig

def spec_fig(sig,fs,fc):
    from scipy import signal as ss
    f,t,z=ss.stft(sig,fs=fs,nperseg=min(64,len(sig)),noverlap=min(48,max(0,len(sig)//2)),return_onesided=False)
    f=np.fft.fftshift(f);z=np.fft.fftshift(z,axes=0);p=20*np.log10(np.maximum(abs(z),1e-10))
    fig,ax=plt.subplots(figsize=(7,3.8));im=ax.pcolormesh(t,(fc+f)/1e9,p,shading="auto",cmap="viridis");ax.set(xlabel="Time (s)",ylabel="Frequency (GHz)");fig.colorbar(im,ax=ax,pad=.02).set_label("Power (dB)");fig.tight_layout();return fig

def constellation(i,q):
    n=min(1500,len(i));fig,ax=plt.subplots(figsize=(6.8,3.8));ax.scatter(i[:n],q[:n],s=6,alpha=.65);ax.set(xlim=(-1.6,1.6),ylim=(-1.6,1.6),xlabel="I",ylabel="Q");ax.grid(alpha=.2);ax.axhline(0,lw=.5,alpha=.3);ax.axvline(0,lw=.5,alpha=.3);fig.tight_layout();return fig

loaded=get_data();model,model_path=get_model()
if loaded is None: st.error("Missing data/processed/X_test.npy, y_test.npy, snr_test.npy or modulation_classes.npy.");st.stop()
if model is None: st.error("No CNN .keras model found in saved_models/ or models/. ");st.stop()
X,y,snr,classes=loaded
if "idx" not in st.session_state: st.session_state.idx=0
if "recent" not in st.session_state: st.session_state.recent=[]
if "logs" not in st.session_state: st.session_state.logs=[]
idx=st.session_state.idx

i,q,sig=iq_parts(X[idx]);prediction,conf,probs,inf_ms=predict(sig,model,classes);actual=str(classes[int(y[idx])]);snr_v=float(snr[idx])
if st.session_state.get("last")!=idx:
    now=datetime.now().strftime("%H:%M:%S");st.session_state.recent.insert(0,(now,prediction,conf*100));st.session_state.recent=st.session_state.recent[:5]
    st.session_state.logs=[f"[{now}] Prediction: {prediction} ({conf*100:.2f}%)",f"[{now}] Inference completed.",f"[{now}] Spectrogram generated.",f"[{now}] Preprocessing completed.",f"[{now}] Signal acquired successfully."];st.session_state.last=idx

FC=2.450e9;FS=2.4e6
st.markdown('<div class="dashboard-title">AI BASED RF SPECTRUM SIGNAL IDENTIFICATION SYSTEM</div>',unsafe_allow_html=True)
L,CL,CR,R=st.columns([1.05,2,2,1.05],gap="small")
with L:
    st.markdown('<div class="panel"><div class="panel-title">SYSTEM STATUS</div><div class="box">'+''.join([f'<div class="row"><span>{a}</span><span class="val {"green" if a=="Status" else ""}">{b}</span></div>' for a,b in [("SDR Device","Dataset"),("Center Frequency","2.450 GHz"),("Bandwidth","20 MHz"),("Sample Rate","2.4 MSPS"),("Gain","30 dB"),("Status","Acquiring"),("Time",datetime.now().strftime("%H:%M:%S"))]])+'</div></div>',unsafe_allow_html=True)
    if st.button("STOP ACQUISITION"): st.info("Offline Dataset mode: acquisition control is a UI control only.")
    st.markdown('<div class="panel"><div class="panel-title">PREDICTION RESULT</div><div class="box"><div class="label">MODULATION TYPE</div><div class="prediction">'+prediction+'</div></div><div class="box"><div class="label">CONFIDENCE SCORE</div><div class="confidence">'+f'{conf*100:.2f}%'+'</div></div><div class="box"><div class="label">PROBABILITY DISTRIBUTION</div>',unsafe_allow_html=True)
    for j in np.argsort(probs)[::-1][:5]:
        pct=float(probs[j]*100);name=str(classes[j]);st.markdown(f'<div class="prob"><span class="pname">{name}</span><span class="track"><span class="fill" style="display:block;width:{max(1,min(100,pct)):.2f}%"></span></span><span class="pct">{pct:.2f}%</span></div>',unsafe_allow_html=True)
    st.markdown('</div></div></div>',unsafe_allow_html=True)
with CL:
    st.markdown('<div class="panel"><div class="panel-title">TIME DOMAIN SIGNAL</div>',unsafe_allow_html=True);st.pyplot(time_fig(i,q),use_container_width=True);plt.close("all");st.markdown('</div>',unsafe_allow_html=True)
    st.markdown('<div class="panel"><div class="panel-title">SPECTROGRAM</div>',unsafe_allow_html=True);st.pyplot(spec_fig(sig,FS,FC),use_container_width=True);plt.close("all");st.markdown('</div>',unsafe_allow_html=True)
with CR:
    st.markdown('<div class="panel"><div class="panel-title">FREQUENCY SPECTRUM</div>',unsafe_allow_html=True);st.pyplot(fft_fig(sig,FS,FC),use_container_width=True);plt.close("all");st.markdown('</div>',unsafe_allow_html=True)
    st.markdown('<div class="panel"><div class="panel-title">CONSTELLATION DIAGRAM</div>',unsafe_allow_html=True);st.pyplot(constellation(i,q),use_container_width=True);plt.close("all");st.markdown('</div>',unsafe_allow_html=True)
with R:
    st.markdown('<div class="panel"><div class="panel-title">ACQUISITION INFO</div><div class="box">'+''.join([f'<div class="row"><span>{a}</span><span class="val">{b}</span></div>' for a,b in [("Center Freq.","2.450 GHz"),("Bandwidth","20 MHz"),("Sample Rate","2.4 MSPS"),("Gain","30 dB"),("FFT Size","2048"),("Averaging","10"),("Packet Count","1523"),("Elapsed Time","00:02:35")]])+'</div></div>',unsafe_allow_html=True)
    st.markdown('<div class="panel"><div class="panel-title">CLASSIFICATION INFO</div><div class="box">'+''.join([f'<div class="row"><span>{a}</span><span class="val">{b}</span></div>' for a,b in [("Model","CNN"),("Input Type","IQ Signal"),("Inference Time",f"{inf_ms:.1f} ms"),("Threshold","90 %"),("Device","CPU")]])+'</div></div>',unsafe_allow_html=True)
    st.markdown('<div class="panel"><div class="panel-title">RECENT PREDICTIONS</div><div class="box">',unsafe_allow_html=True)
    for tm,mod,pc in st.session_state.recent: st.markdown(f'<div class="recent"><span>{tm}</span><span class="rmod">{mod}</span><span>{pc:.2f}%</span></div>',unsafe_allow_html=True)
    st.markdown('</div></div>',unsafe_allow_html=True)

# Small selector is kept below the main visualization grid so the screenshot layout remains intact.
st.markdown('<div class="panel">',unsafe_allow_html=True)
a,b,c=st.columns([1.2,1,4]);
with a: new_idx=st.number_input("Dataset Sample",0,len(X)-1,int(idx),1)
with b: st.metric("Actual Label",actual)
with c: st.write(f"**SNR:** {snr_v:.0f} dB  |  **Sample:** {idx+1}/{len(X)}  |  **Model:** `{os.path.basename(model_path)}`")
if int(new_idx)!=idx: st.session_state.idx=int(new_idx);st.rerun()
st.markdown('</div>',unsafe_allow_html=True)

st.markdown('<div class="panel"><div class="panel-title" style="text-align:left">SYSTEM LOGS</div><div class="logs">'+'<br>'.join(st.session_state.logs)+'</div></div>',unsafe_allow_html=True)
st.markdown('<div style="display:flex;justify-content:space-between;color:#8b999f;font-size:11px;padding:2px 12px"><span>AI Based RF Spectrum Signal Identification System</span><span>Designed for RF Signal Analysis &nbsp;|&nbsp; Streamlit Dashboard &nbsp;|&nbsp; v1.0</span></div>',unsafe_allow_html=True)
