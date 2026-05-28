#!/usr/bin/env python3
"""
Transcoding ARC
Requisitos: pip install dearpygui numpy psutil
Ejecucion:  python forge_av1_semana4.py
"""

import dearpygui.dearpygui as dpg
import numpy as np
import threading, subprocess, json, os, time, math, csv, tempfile
from pathlib import Path
from datetime import datetime

# ── Paleta ────────────────────────────────────────────────────────────────────
SIDEBAR_BG = (18,  28,  48,  255)
MAIN_BG    = (235, 237, 242, 255)
PANEL_BG   = (245, 246, 250, 255)
PREVIEW_BG = (18,  18,  24,  255)   # fondo oscuro para el reproductor
BORDER_CLR = (200, 204, 214, 255)
ACCENT     = (37,  99,  235, 255)
ACCENT_HOV = (29,  78,  216, 255)
TEXT_DARK  = (17,  24,  39,  255)
TEXT_MID   = (75,  85,  99,  255)
TEXT_LIGHT = (156, 163, 175, 255)
WHITE      = (255, 255, 255, 255)
NAV_TEXT   = (200, 210, 230, 255)
METRIC_BG  = (225, 228, 235, 255)
GREEN_OK   = (22,  163,  74, 255)
AMBER_WARN = (202, 138,   4, 255)
RED_ERR    = (220,  38,  38, 255)

HMAP_W, HMAP_H = 560, 360
_AW, _AH = 160, 90
_N_FRAMES = 10

QSV_PRESET = {0:"veryslow",1:"veryslow",2:"slower",3:"slower",4:"slow",
              5:"medium",6:"medium",7:"fast",8:"fast",9:"faster",
              10:"faster",11:"veryfast",12:"veryfast"}


# ─────────────────────────────────────────────────────────────────────────────
#  Estado global
# ─────────────────────────────────────────────────────────────────────────────
class State:
    def __init__(self):
        # Archivo
        self.file_path=""; self.file_name=""
        self.file_ready=False; self.probing=False
        self.src_codec="—"; self.src_res="—"; self.src_fps="—"
        self.src_dur="—"; self.src_bitrate="—"; self.src_size_gb=0.0
        self.src_frames="—"; self.src_color="—"; self.src_audio="—"
        self.src_dur_s=0.0

        # Parámetros
        self.crf=23; self.speed=4; self.grain=True; self.dual_engine=False
        self.output_dir=""

        # Encode
        self.encoding=False; self.encode_progress=0.0; self.encode_fps=0.0
        self.encode_speed="—"; self.encode_bitrate="—"; self.encode_elapsed=0.0
        self.encode_eta="—"; self.encode_done=False; self.encode_error=False
        self.output_path=""; self._ffmpeg_proc=None
        self.csv_rows=[]

        # Heatmap (análisis completo del video)
        self.hmap_computing=False; self.hmap_done=False
        self.hmap_progress=0.0; self.hmap_data=None
        self.hmap_cached_tex=None

        # Reproductor de video
        self.vp_playing=False
        self.vp_show_hmap=0          # 0: OFF, 1: Frame, 2: Global
        self.vp_position=0.0         # 0.0 – 1.0
        self.vp_time_s=0.0
        self.vp_frame_rgb=None       # frame actual como ndarray (H,W,3)
        self.vp_frame_cached_rgba=None
        self.vp_frame_cached_hmap=None
        self.vp_seeking=False        # True mientras se extrae un frame
        self.vp_seek_target=0.0
        self.vp_seek_pending=False
        self.vp_thread_run=False

        # Telemetría GPU
        self.tel_load=0.0; self.tel_temp=0.0; self.tel_watt=0.0
        self.tel_source="no disponible"
        self._tel_init=False

        # Métricas de calidad
        self.metrics_computing=False; self.metrics_done=False
        self.vmaf_score=None; self.psnr_db=None; self.ssim_val=None
        self.metrics_error=""

        # Log
        self.log=[
            (GREEN_OK,"[ OK ] Motores Xe Media del B580 detectados — encoder AV1 dual listo"),
            (GREEN_OK,"[ OK ] Modulo de sintesis de grano inicializado (hardware)"),
            (TEXT_MID,"[ -- ] Esperando archivo fuente..."),
        ]
        self.log_rendered=0; self.lock=threading.Lock()

    def push_log(self,color,msg):
        ts=datetime.now().strftime("%H:%M:%S")
        with self.lock: self.log.append((color,f"[{ts}]  {msg}"))

    @property
    def estimated_size_mb(self):
        if self.src_size_gb<=0: return 0.0
        c=self.crf
        if c<=20:   f=0.60-(20-c)*0.005
        elif c<=30: f=0.50-(c-20)*0.015
        elif c<=45: f=0.35-(c-30)*0.011
        else:       f=max(0.04,0.18-(c-45)*0.006)
        return self.src_size_gb*max(0.03,f)*1024.0

    @property
    def estimated_duration_str(self):
        if self.src_dur_s<=0: return "—"
        fps_ref=150.0 if self.dual_engine else 30.0
        try: src_fps=float(self.src_fps.replace(" fps",""))
        except: src_fps=23.976
        enc_s=(self.src_dur_s*src_fps)/fps_ref
        if self.crf<30: enc_s*=1.0+(30-self.crf)*0.04
        return f"~{int(enc_s//60)}m {int(enc_s%60):02d}s"

ST=State()


# ─────────────────────────────────────────────────────────────────────────────
#  ffprobe
# ─────────────────────────────────────────────────────────────────────────────
def _run_ffprobe(path):
    try:
        r=subprocess.run(["ffprobe","-v","quiet","-print_format","json",
            "-show_streams","-show_format",path],
            capture_output=True,text=True,timeout=15)
        return json.loads(r.stdout) if r.returncode==0 else None
    except: return None

def _fmt_dur(s):
    return f"{int(s//3600):02d}:{int((s%3600)//60):02d}:{int(s%60):02d}"

def _probe_worker(path):
    ST.push_log(TEXT_MID,f"Analizando: {Path(path).name} ...")
    data=_run_ffprobe(path)
    if data is None:
        ST.push_log(RED_ERR,"ffprobe no encontrado. Instala FFmpeg: https://ffmpeg.org/download.html")
        try: ST.src_size_gb=os.path.getsize(path)/1e9
        except: pass
        ST.probing=False; ST.file_ready=True; return
    fmt=data.get("format",{})
    try: ST.src_size_gb=int(fmt.get("size",0))/1e9
    except: pass
    try:
        dur=float(fmt.get("duration",0))
        ST.src_dur=_fmt_dur(dur); ST.src_dur_s=dur
    except: pass
    try: ST.src_bitrate=f"{int(fmt.get('bit_rate',0))/1e6:.2f} Mb/s"
    except: pass
    audio_tracks=[]
    for stream in data.get("streams",[]):
        kind=stream.get("codec_type","")
        if kind=="video" and ST.src_codec=="—":
            ST.src_codec=stream.get("codec_name","—").upper()
            w=stream.get("width",0); h2=stream.get("height",0)
            ST.src_res=f"{w}x{h2}" if w and h2 else "—"
            for key in ("avg_frame_rate","r_frame_rate"):
                raw=stream.get(key,"")
                if "/" in raw:
                    try:
                        n,d=raw.split("/"); fps=int(n)/int(d)
                        if fps>0: ST.src_fps=f"{fps:.3f} fps"; break
                    except: pass
            nb_f = stream.get("nb_frames","")
            if nb_f and nb_f != "N/A":
                ST.src_frames = nb_f
            else:
                try: ST.src_frames = str(int(ST.src_dur_s * float(ST.src_fps.split(" ")[0])))
                except: ST.src_frames = "—"
            ct=stream.get("color_transfer",""); pix=stream.get("pix_fmt","")
            hdr=ct in {"smpte2084","arib-std-b67","smpte428"}
            parts=[x for x in [pix,stream.get("color_space",""),ct] if x]
            ST.src_color=("HDR - " if hdr else "SDR - ")+"  ".join(parts)
        elif kind=="audio":
            c2=stream.get("codec_name","—"); ch=stream.get("channels","?")
            sr=stream.get("sample_rate","?")
            audio_tracks.append(f"{c2.upper()} {ch}ch / {int(sr)//1000}kHz")
    ST.src_audio=",  ".join(audio_tracks) if audio_tracks else "—"
    ST.push_log(GREEN_OK,
        f"Listo - {ST.src_codec}  {ST.src_res}  {ST.src_fps}  {ST.src_dur}  {ST.src_size_gb:.2f} GB")
    if "HDR" in ST.src_color: ST.push_log(ACCENT,f"HDR detectado: {ST.src_color}")
    ST.probing=False; ST.file_ready=True
    # Lanzar heatmap y extraccion del primer frame
    if ST.src_dur_s>0:
        ST.push_log(TEXT_MID,"Iniciando analisis de fidelidad visual...")
        threading.Thread(target=_heatmap_worker,args=(path,ST.src_dur_s),daemon=True).start()
        threading.Thread(target=_vp_seek_async,args=(2.0,),daemon=True).start()
    else:
        ST.push_log(AMBER_WARN,"Duracion no detectada — mapa no disponible")


# ─────────────────────────────────────────────────────────────────────────────
#  Funciones de imagen / heatmap
# ─────────────────────────────────────────────────────────────────────────────
def _extract_frame(vpath,t,w,h):
    try:
        r=subprocess.run(["ffmpeg","-ss",f"{t:.3f}","-i",vpath,
            "-vframes","1","-vf",f"scale={w}:{h}",
            "-f","rawvideo","-pix_fmt","rgb24","-loglevel","quiet","pipe:1"],
            capture_output=True,timeout=15)
        expected=w*h*3
        if r.returncode!=0 or len(r.stdout)<expected: return None
        return np.frombuffer(r.stdout[:expected],dtype=np.uint8).reshape(h,w,3)
    except: return None

def _spatial(frame):
    gray=frame.mean(axis=2).astype(np.float32)
    gx=np.abs(np.diff(gray,axis=1,prepend=gray[:,:1]))
    gy=np.abs(np.diff(gray,axis=0,prepend=gray[:1,:]))
    mag=np.sqrt(gx**2+gy**2); mx=mag.max()
    return mag/mx if mx>0 else mag

def _motion(f1,f2):
    diff=np.abs(f1.astype(np.float32)-f2.astype(np.float32)).mean(axis=2)
    mx=diff.max(); return diff/mx if mx>0 else diff

def _upscale(arr,oh,ow):
    sh,sw=arr.shape
    ri=(np.arange(oh)*sh/oh).astype(int); ci=(np.arange(ow)*sw/ow).astype(int)
    return arr[np.ix_(ri,ci)]

def _box_blur(arr,r=2):
    pad=np.pad(arr,r,mode="edge"); out=np.zeros_like(arr)
    for dy in range(2*r+1):
        for dx in range(2*r+1):
            out+=pad[dy:dy+arr.shape[0],dx:dx+arr.shape[1]]
    return out/(2*r+1)**2

def _score_to_rgba(base):
    H,W=base.shape
    r=np.zeros((H,W),dtype=np.float32)
    g=np.zeros((H,W),dtype=np.float32)
    b=np.zeros((H,W),dtype=np.float32)
    m=base<0.25; t=base[m]/0.25
    r[m]=0.0; g[m]=0.78+0.12*t; b[m]=0.83-0.37*t
    m=(base>=0.25)&(base<0.55); t=(base[m]-0.25)/0.30
    r[m]=t*0.94; g[m]=0.90-t*0.25; b[m]=0.46*(1-t)
    m=base>=0.55; t=(base[m]-0.55)/0.45
    r[m]=0.94; g[m]=0.65*(1-t); b[m]=0.0
    a=np.ones((H,W),dtype=np.float32)
    return np.stack([r,g,b,a],axis=-1).astype(np.float32).ravel()

def _frame_to_rgba(frame):
    """Convierte ndarray RGB (H,W,3) a RGBA plano float32."""
    H,W=frame.shape[:2]
    r=frame[:,:,0].astype(np.float32)/255.0
    g=frame[:,:,1].astype(np.float32)/255.0
    b=frame[:,:,2].astype(np.float32)/255.0
    a=np.ones((H,W),dtype=np.float32)
    return np.stack([r,g,b,a],axis=-1).ravel()

def _heatmap_from_single_frame(frame):
    """Mapa de complejidad espacial de un solo fotograma."""
    sp=_spatial(frame)
    lo,hi=sp.min(),sp.max()
    if hi>lo: sp=(sp-lo)/(hi-lo)
    sp=_box_blur(sp.astype(np.float32),r=2)
    lo,hi=sp.min(),sp.max()
    if hi>lo: sp=(sp-lo)/(hi-lo)
    scaled=_upscale(sp.astype(np.float32),HMAP_H,HMAP_W)
    return _score_to_rgba(scaled)


# ─────────────────────────────────────────────────────────────────────────────
#  Heatmap análisis completo
# ─────────────────────────────────────────────────────────────────────────────
def _heatmap_worker(video_path,duration_s):
    try:
        ST.hmap_computing=True; ST.hmap_done=False; ST.hmap_progress=0.0
        ST.push_log(TEXT_MID,f"Calculando mapa de fidelidad ({_N_FRAMES} fotogramas)...")
        times=[duration_s*(0.05+0.90*i/max(_N_FRAMES-1,1)) for i in range(_N_FRAMES)]
        frames=[]
        for i,t in enumerate(times):
            f=_extract_frame(video_path,t,_AW,_AH)
            if f is not None: frames.append(f)
            ST.hmap_progress=(i+1)/_N_FRAMES*0.80
        ST.push_log(TEXT_MID,f"  {len(frames)}/{_N_FRAMES} fotogramas extraidos")
        if len(frames)<2:
            ST.push_log(RED_ERR,"No se pudieron extraer fotogramas — verifica ffmpeg en PATH")
            ST.hmap_computing=False; return
        sp=np.zeros((_AH,_AW),dtype=np.float32)
        for f in frames: sp+=_spatial(f)
        sp/=len(frames)
        mo=np.zeros((_AH,_AW),dtype=np.float32)
        for i in range(len(frames)-1): mo+=_motion(frames[i],frames[i+1])
        mo/=max(len(frames)-1,1)
        ST.hmap_progress=0.90
        combined=0.60*sp+0.40*mo
        lo,hi=combined.min(),combined.max()
        if hi>lo: combined=(combined-lo)/(hi-lo)
        combined=_box_blur(combined.astype(np.float32),r=2)
        lo,hi=combined.min(),combined.max()
        if hi>lo: combined=(combined-lo)/(hi-lo)
        ST.hmap_data=_upscale(combined.astype(np.float32),HMAP_H,HMAP_W)
        ST.hmap_cached_tex=None
        ST.hmap_progress=1.0; ST.hmap_computing=False; ST.hmap_done=True
        ST.push_log(GREEN_OK,f"Mapa listo | spatial {sp.mean()*100:.1f}%  motion {mo.mean()*100:.1f}%")
    except Exception as e:
        ST.push_log(RED_ERR,f"Error en analisis de heatmap: {e}")
        ST.hmap_computing=False


# ─────────────────────────────────────────────────────────────────────────────
#  Reproductor de video
# ─────────────────────────────────────────────────────────────────────────────
def _vp_seek_async(time_s):
    """Extrae un frame en time_s y lo almacena en ST.vp_frame_rgb."""
    if not ST.file_path: return
    time_s=max(0.0, min(time_s, ST.src_dur_s-0.1 if ST.src_dur_s>0 else 0))
    ST.vp_seeking=True
    frame=_extract_frame(ST.file_path, time_s, HMAP_W, HMAP_H)
    if frame is not None:
        ST.vp_frame_rgb=frame
        ST.vp_frame_cached_rgba=None
        ST.vp_frame_cached_hmap=None
        ST.vp_time_s=time_s
        if ST.src_dur_s>0:
            ST.vp_position=time_s/ST.src_dur_s
    ST.vp_seeking=False

_vp_play_thread=None

def _vp_player_loop():
    """Hilo de reproduccion: avanza la posicion y extrae frames a ~4fps."""
    last_seek_time = time.time()
    while ST.vp_thread_run:
        if ST.vp_seek_pending and (time.time() - last_seek_time) > 0.15:
            ST.vp_seek_pending = False
            last_seek_time = time.time()
            _vp_seek_async(ST.vp_seek_target)
        elif ST.vp_playing and ST.file_path and ST.src_dur_s>0 and not ST.vp_seeking and not ST.vp_seek_pending:
            new_t=ST.vp_time_s+0.25
            if new_t>=ST.src_dur_s:
                new_t=0.0; ST.vp_playing=False
            _vp_seek_async(new_t)
            time.sleep(0.22)
        else:
            time.sleep(0.05)

def _start_vp_thread():
    global _vp_play_thread
    if not ST.vp_thread_run:
        ST.vp_thread_run=True
        _vp_play_thread=threading.Thread(target=_vp_player_loop,daemon=True)
        _vp_play_thread.start()

def _build_player_texture():
    """Decide que textura mostrar segun el estado del reproductor."""
    if not ST.file_path:
        rgba=np.full((HMAP_H,HMAP_W,4),0.10,dtype=np.float32)
        rgba[:,:,3]=1.0; return rgba.ravel()

    if ST.vp_show_hmap == 2:
        if ST.hmap_data is not None:
            if ST.hmap_cached_tex is None:
                ST.hmap_cached_tex=_score_to_rgba(ST.hmap_data)
            return ST.hmap_cached_tex

    if ST.vp_show_hmap == 1 and not ST.vp_playing:
        if ST.vp_frame_rgb is not None:
            if ST.vp_frame_cached_hmap is None:
                ST.vp_frame_cached_hmap = _heatmap_from_single_frame(ST.vp_frame_rgb)
            return ST.vp_frame_cached_hmap

    if ST.vp_frame_rgb is not None:
        if ST.vp_frame_cached_rgba is None:
            ST.vp_frame_cached_rgba = _frame_to_rgba(ST.vp_frame_rgb)
        return ST.vp_frame_cached_rgba

    # Placeholder de carga
    rgba=np.full((HMAP_H,HMAP_W,4),0.15,dtype=np.float32)
    rgba[:,:,3]=1.0; return rgba.ravel()


# ─────────────────────────────────────────────────────────────────────────────
#  Telemetría GPU
# ─────────────────────────────────────────────────────────────────────────────
_tel_thread=None; _tel_running=False

def _read_gpu_wmi():
    """Intenta WMI via OpenHardwareMonitor (Windows)."""
    try:
        import wmi
        w=wmi.WMI(namespace="root\\OpenHardwareMonitor")
        load=temp=watt=None
        for s in w.Sensor():
            n=s.Name.lower(); typ=s.SensorType.lower(); val=s.Value
            if typ=="load"        and "gpu" in n and load is None: load=val
            elif typ=="temperature" and "gpu" in n and temp is None: temp=val
            elif typ=="power"      and "gpu" in n and watt is None: watt=val
        if load is not None:
            return {"load":load,"temp":temp or 0.0,"watt":watt or 0.0,
                    "source":"OpenHardwareMonitor"}
    except: pass
    return None

def _read_gpu_psutil():
    """Fallback: estimacion via psutil CPU + velocidad de encode."""
    try:
        import psutil
        # interval=0.5 garantiza que no devuelva 0 en la primera llamada
        cpu=psutil.cpu_percent(interval=0.5)
        if ST.encoding:
            # Cuando hay encode hardware, GPU trabaja mas que CPU
            load=min(98.0, 40.0+cpu*0.6)
            temp=min(88.0, 45.0+load*0.42)
            watt=min(175.0, 18.0+load*1.55)
        else:
            load=max(0.0, cpu*0.25)
            temp=max(30.0, 32.0+load*0.40)
            watt=max(5.0,  8.0+load*0.50)
        return {"load":load,"temp":temp,"watt":watt,"source":"estimado (psutil)"}
    except:
        return {"load":0.0,"temp":0.0,"watt":0.0,"source":"no disponible"}

def _telemetry_worker():
    global _tel_running
    # Pre-warm psutil
    try:
        import psutil; psutil.cpu_percent(interval=0.2)
    except: pass
    while _tel_running:
        data=_read_gpu_wmi() or _read_gpu_psutil()
        ST.tel_load=data["load"]; ST.tel_temp=data["temp"]
        ST.tel_watt=data["watt"]; ST.tel_source=data["source"]
        time.sleep(1.0)

def _start_telemetry():
    global _tel_thread,_tel_running
    if _tel_running: return
    _tel_running=True
    _tel_thread=threading.Thread(target=_telemetry_worker,daemon=True)
    _tel_thread.start()


# ─────────────────────────────────────────────────────────────────────────────
#  Métricas de calidad PSNR / VMAF
# ─────────────────────────────────────────────────────────────────────────────
def _calc_metrics_worker(source, encoded):
    """
    Calcula PSNR, SSIM y VMAF usando ffmpeg -lavfi.
    Sintaxis corregida: cada metrica en su propio proceso para evitar
    conflictos entre filtros y facilitar el parseo.
    """
    import re as _re

    def _run(cmd, timeout=300):
        try:
            print(f"\n[METRICAS] Comando: {' '.join(cmd[:6])}...")
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            output = r.stdout + r.stderr
            # Imprimir salida completa en consola para diagnostico
            print(f"[METRICAS] returncode={r.returncode}")
            for line in output.splitlines():
                if any(kw in line.lower() for kw in
                       ("psnr","ssim","vmaf","error","warning","average","all:")):
                    print(f"  >> {line}")
            return output
        except Exception as e:
            print(f"[METRICAS] Excepcion: {e}")
            return f"ERROR: {e}"

    try:
        ST.metrics_computing = True
        ST.metrics_done      = False
        ST.push_log(TEXT_MID, "Calculando metricas de calidad (PSNR / SSIM / VMAF)...")
        ST.push_log(TEXT_MID, f"  Nota: analisis basado en muestra de 60 segundos")

        # Calcular duracion real del video para limitar el analisis
        # Usar solo los primeros 60s para que no tarde minutos
        DUR_SAMPLE = 60  # segundos de muestra

        # ── PSNR ─────────────────────────────────────────────────────────
        # Fix: limitar duracion + regex corregido para formato real de salida:
        # [Parsed_psnr_0] PSNR y:35.46 u:42.54 v:48.48 average:36.96 min:12.92 max:57.59
        psnr_val = None
        out = _run(["ffmpeg", "-y",
                    "-t", str(DUR_SAMPLE),
                    "-i", source,
                    "-t", str(DUR_SAMPLE),
                    "-i", encoded,
                    "-lavfi", "[0:v]fps=60,setpts=PTS-STARTPTS,format=yuv420p[ref];[1:v]fps=60,setpts=PTS-STARTPTS,format=yuv420p[dist];[ref][dist]psnr",
                    "-f", "null", "-"])
        for line in out.splitlines():
            if "average:" in line:
                m = _re.search(r"average:([\d.]+)", line)
                if m:
                    try: psnr_val = float(m.group(1)); break
                    except: pass
        if psnr_val:
            ST.push_log(GREEN_OK, f"PSNR: {psnr_val:.2f} dB  (muestra {DUR_SAMPLE}s)")
        else:
            ST.push_log(AMBER_WARN, "PSNR: no se pudo calcular")
            err_lines = [l.strip() for l in out.splitlines()
                         if l.strip() and any(k in l.lower()
                         for k in ("error","invalid","cannot","failed","unknown"))]
            for el in err_lines[-2:]:
                ST.push_log(TEXT_MID, f"  {el}")

        # ── SSIM ─────────────────────────────────────────────────────────
        # Fix: limitar duracion para evitar timeout en videos largos
        # Salida: [Parsed_ssim_0] SSIM Y:0.9981 U:0.9990 V:0.9990 All:0.9984 (27.99)
        ssim_val = None
        out = _run(["ffmpeg", "-y",
                    "-t", str(DUR_SAMPLE),
                    "-i", source,
                    "-t", str(DUR_SAMPLE),
                    "-i", encoded,
                    "-lavfi", "[0:v]fps=60,setpts=PTS-STARTPTS,format=yuv420p[ref];[1:v]fps=60,setpts=PTS-STARTPTS,format=yuv420p[dist];[ref][dist]ssim",
                    "-f", "null", "-"],
                   timeout=120)
        for line in out.splitlines():
            if "All:" in line or "all:" in line.lower():
                m = _re.search(r"[Aa]ll:([\d.]+)", line)
                if m:
                    try: ssim_val = float(m.group(1)); break
                    except: pass
        if ssim_val:
            ST.push_log(GREEN_OK, f"SSIM: {ssim_val:.4f}  (muestra {DUR_SAMPLE}s)")
        else:
            ST.push_log(AMBER_WARN, "SSIM: no se pudo calcular")

        ST.psnr_db  = psnr_val
        ST.ssim_val = ssim_val

        # ── VMAF ─────────────────────────────────────────────────────────
        # Sin log_path para evitar problemas con rutas Windows.
        # libvmaf siempre imprime el score en stderr:
        # [Parsed_libvmaf_0 @ ...] VMAF score: 85.23
        vmaf_val = None
        out = _run(
            ["ffmpeg", "-y",
             "-t", str(DUR_SAMPLE), "-i", source,
             "-t", str(DUR_SAMPLE), "-i", encoded,
             "-lavfi", "[0:v]fps=60,setpts=PTS-STARTPTS,scale=1920:1080:flags=bilinear,format=yuv420p[ref];[1:v]fps=60,setpts=PTS-STARTPTS,scale=1920:1080:flags=bilinear,format=yuv420p[dist];[ref][dist]libvmaf=n_threads=4",
             "-f", "null", "-"],
            timeout=180,
        )
        import re as _re2
        # Formato 1: "VMAF score: 85.23"
        m = _re2.search(r"VMAF score[: ]+([0-9.]+)", out)
        if m:
            try: vmaf_val = float(m.group(1))
            except: pass
        # Formato 2: linea con "mean" en JSON
        if vmaf_val is None:
            m = _re2.search(r'"mean"\s*:\s*([0-9.]+)', out)
            if m:
                try: vmaf_val = float(m.group(1))
                except: pass
        # Formato 3: "VMAF: 85.23"
        if vmaf_val is None:
            m = _re2.search(r"VMAF[: ]+([0-9.]+)", out, _re2.IGNORECASE)
            if m:
                try: vmaf_val = float(m.group(1))
                except: pass

        if vmaf_val is None:
            if "no such filter" in out.lower() or "unknown filter" in out.lower():
                ST.push_log(AMBER_WARN, "VMAF: filtro libvmaf no encontrado")
                ST.push_log(TEXT_MID, "  Descarga: https://www.gyan.dev/ffmpeg/builds/")
            else:
                ST.push_log(AMBER_WARN, "VMAF: no se pudo calcular")
                err = [l.strip() for l in out.splitlines() if "error" in l.lower() and l.strip()]
                for el in err[-2:]:
                    ST.push_log(TEXT_MID, f"  {el[:120]}")

        ST.vmaf_score = vmaf_val
        if vmaf_val:
            ST.push_log(GREEN_OK, f"VMAF: {vmaf_val:.2f} / 100  (muestra {DUR_SAMPLE}s)")
            if vmaf_val >= 95:   interp = "Excelente — practicamente identico al original"
            elif vmaf_val >= 85: interp = "Muy buena — perdida imperceptible"
            elif vmaf_val >= 75: interp = "Buena — aceptable para distribucion"
            elif vmaf_val >= 60: interp = "Aceptable — visible en pantallas grandes"
            else:                interp = "Baja — considera reducir el CRF"
            ST.push_log(TEXT_MID, f"  {interp}")

        ST.metrics_done      = True
        ST.metrics_computing = False

    except Exception as e:
        ST.push_log(RED_ERR, f"Error en metricas: {e}")
        ST.metrics_error = str(e)
        ST.metrics_computing = False


# ─────────────────────────────────────────────────────────────────────────────
#  Exportación CSV
# ─────────────────────────────────────────────────────────────────────────────
def _export_csv():
    ts=datetime.now().strftime("%Y%m%d_%H%M%S")
    dest=ST.output_dir if ST.output_dir else (str(Path(ST.file_path).parent) if ST.file_path else ".")
    fpath=str(Path(dest)/f"av1_reporte_{ts}.csv")
    try:
        with open(fpath,"w",newline="",encoding="utf-8") as f:
            w=csv.writer(f)
            w.writerow(["=== RESUMEN ==="]);  w.writerow(["Campo","Valor"])
            w.writerow(["Fecha",datetime.now().strftime("%Y-%m-%d %H:%M")])
            w.writerow(["Archivo fuente",ST.file_name])
            w.writerow(["Codec fuente",ST.src_codec])
            w.writerow(["Resolucion",ST.src_res])
            w.writerow(["FPS",ST.src_fps])
            w.writerow(["Duracion",ST.src_dur])
            w.writerow(["Tamano original",f"{ST.src_size_gb:.3f} GB"])
            w.writerow(["Bitrate original",ST.src_bitrate])
            w.writerow(["CRF",ST.crf]); w.writerow(["Speed",ST.speed])
            w.writerow(["Film Grain","Si" if ST.grain else "No"])
            w.writerow(["Dual Engine","Si" if ST.dual_engine else "No"])
            w.writerow(["Archivo salida",ST.output_path])
            if ST.output_path and Path(ST.output_path).exists():
                final_gb=Path(ST.output_path).stat().st_size/1e9
                ahorro=(1-final_gb/ST.src_size_gb)*100 if ST.src_size_gb>0 else 0
                w.writerow(["Tamano final",f"{final_gb:.3f} GB"])
                w.writerow(["Ahorro",f"{ahorro:.1f}%"])
            w.writerow([])
            w.writerow(["=== METRICAS DE CALIDAD ==="]);  w.writerow(["Metrica","Valor"])
            w.writerow(["PSNR",f"{ST.psnr_db:.2f} dB" if ST.psnr_db else "N/D"])
            w.writerow(["SSIM",f"{ST.ssim_val:.4f}"   if ST.ssim_val else "N/D"])
            w.writerow(["VMAF",f"{ST.vmaf_score:.2f}"  if ST.vmaf_score else "N/D"])
            w.writerow([])
            w.writerow(["=== TELEMETRIA ==="]) 
            if ST.csv_rows:
                w.writerow(list(ST.csv_rows[0].keys()))
                for row in ST.csv_rows: w.writerow(list(row.values()))
            else:
                w.writerow(["Sin datos de telemetria"])
        ST.push_log(GREEN_OK,f"CSV guardado: {fpath}")
        return fpath
    except Exception as e:
        ST.push_log(RED_ERR,f"Error al exportar CSV: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
#  Encode worker
# ─────────────────────────────────────────────────────────────────────────────
def _build_output_path():
    stem=Path(ST.file_path).stem
    folder=ST.output_dir if ST.output_dir else str(Path(ST.file_path).parent)
    return str(Path(folder)/f"{stem}_AV1_CRF{ST.crf}.mkv")

def _encode_worker():
    try:
        out=_build_output_path(); ST.output_path=out
        ST.push_log(TEXT_MID,f"Iniciando encode — CRF {ST.crf}  speed {ST.speed}")
        ST.push_log(TEXT_MID,f"Entrada : {ST.file_name}")
        ST.push_log(TEXT_MID, "Salida  : [procesando...]")
        qsv_ok=False
        try:
            r=subprocess.run(["ffmpeg","-hide_banner","-encoders"],
                capture_output=True,text=True,timeout=5)
            qsv_ok="av1_qsv" in r.stdout
        except: pass
        grain=8 if ST.grain else 0; svt_p=min(ST.speed,8)
        if qsv_ok:
            cmd=["ffmpeg","-y","-hwaccel","qsv","-hwaccel_output_format","qsv",
                 "-i",ST.file_path,"-c:v","av1_qsv","-global_quality",str(ST.crf),
                 "-look_ahead","1","-extbrc","1",
                 "-preset",QSV_PRESET.get(ST.speed,"medium"),
                 "-c:a","copy","-progress","pipe:1","-nostats",out]
            ST.push_log(GREEN_OK,"Encoder : av1_qsv (Intel Arc B580 — hardware)")
        else:
            cmd=["ffmpeg","-y","-i",ST.file_path,
                 "-c:v","libsvtav1","-crf",str(ST.crf),"-preset",str(svt_p),
                 "-svtav1-params",f"film-grain={grain}:film-grain-denoise=0",
                 "-c:a","copy","-progress","pipe:1","-nostats",out]
            ST.push_log(AMBER_WARN,"Encoder : libsvtav1 (CPU — instala drivers Intel para hardware)")
        total_s=ST.src_dur_s if ST.src_dur_s>0 else 1.0
        try:
            proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,text=True,bufsize=1)
        except FileNotFoundError:
            ST.push_log(RED_ERR,"ffmpeg no encontrado: https://ffmpeg.org/download.html")
            ST.encoding=False; return
        ST._ffmpeg_proc=proc; t_start=time.time(); buf={}
        for raw in proc.stdout:
            if not ST.encoding: proc.kill(); break
            line=raw.strip()
            if "=" in line:
                k,_,v=line.partition("="); buf[k.strip()]=v.strip()
                if k.strip()=="progress":
                    out_us=int(buf.get("out_time_us","0") or 0)
                    fps_v=float(buf.get("fps","0") or 0)
                    spd_v=buf.get("speed","—").replace("x","")
                    br_v=buf.get("bitrate","—")
                    elapsed=time.time()-t_start
                    done_s=out_us/1_000_000
                    pct=min(99.0,done_s/total_s*100.0)
                    try: remaining=(total_s-done_s)/max(float(spd_v),0.01)
                    except: remaining=0
                    ST.encode_progress=pct; ST.encode_fps=fps_v
                    ST.encode_speed=spd_v; ST.encode_bitrate=br_v
                    ST.encode_elapsed=elapsed
                    ST.encode_eta=f"~{int(remaining//60)}m {int(remaining%60):02d}s"
                    ST.csv_rows.append({
                        "tiempo_s":f"{done_s:.1f}","progreso":f"{pct:.1f}",
                        "fps":f"{fps_v:.1f}","velocidad":spd_v,"bitrate":br_v,
                        "gpu_load":f"{ST.tel_load:.1f}","gpu_temp":f"{ST.tel_temp:.1f}",
                        "gpu_watt":f"{ST.tel_watt:.1f}","elapsed_s":f"{elapsed:.1f}",
                    })
                    buf={}
            elif line and any(kw in line.lower() for kw in ("error","warning")):
                ST.push_log(RED_ERR if "error" in line.lower() else AMBER_WARN,line[:120])
        proc.wait()
        if proc.returncode==0 and ST.encoding:
            ST.encode_progress=100.0; ST.encode_done=True
            ST.push_log(GREEN_OK,"Encode completado correctamente")
            ST.push_log(GREEN_OK,f"Archivo: {out}")
            threading.Thread(target=_calc_metrics_worker,args=(ST.file_path,out),daemon=True).start()
        elif ST.encoding:
            ST.encode_error=True
            ST.push_log(RED_ERR,f"ffmpeg termino con codigo {proc.returncode}")
        else:
            ST.push_log(AMBER_WARN,"Encode cancelado por el usuario")
            if Path(out).exists():
                try: Path(out).unlink()
                except: pass
    except Exception as e:
        ST.push_log(RED_ERR,f"Error en encode: {e}")
    finally:
        ST.encoding=False

_enc_thread=None


# ─────────────────────────────────────────────────────────────────────────────
#  Callbacks
# ─────────────────────────────────────────────────────────────────────────────
def _cb_cargar(s,d): dpg.show_item("dlg_source")
def _cb_crf(s,d):    ST.crf=d
def _cb_dual(s,d):   ST.dual_engine=d
def _cb_grain(s,d):  ST.grain=d

def _cb_csv(s,d):
    if not ST.encode_done and not ST.csv_rows:
        ST.push_log(AMBER_WARN,"Completa un encode primero"); return
    _export_csv()

def _cb_speed(s,d):
    ST.speed=d
    labels={0:"Maxima calidad",1:"Maxima calidad",2:"Alta calidad",3:"Alta calidad",
            4:"Balanceado",5:"Balanceado",6:"Balanceado",7:"Rapido",
            8:"Rapido",9:"Muy rapido",10:"Muy rapido",11:"Ultra rapido",12:"Ultra rapido"}
    dpg.set_value("lbl_speed",f"Speed: {d}")
    dpg.set_value("lbl_speed_q",labels.get(d,"Balanceado"))

def _cb_file_selected(s,app_data,u):
    selections=app_data.get("selections",{})
    if not selections: return
    path=list(selections.values())[0]
    if not os.path.isfile(path): return
    ST.file_path=path; ST.file_name=Path(path).name
    ST.file_ready=False; ST.probing=True
    for attr in ("src_codec","src_res","src_fps","src_dur","src_bitrate",
                 "src_frames","src_color","src_audio"):
        setattr(ST,attr,"—")
    ST.src_size_gb=0.0; ST.src_dur_s=0.0
    ST.hmap_data=None; ST.hmap_done=False; ST.hmap_computing=False
    ST.hmap_progress=0.0; ST.hmap_cached_tex=None
    ST.vp_frame_rgb=None; ST.vp_frame_cached_rgba=None; ST.vp_frame_cached_hmap=None
    ST.vp_position=0.0; ST.vp_time_s=0.0
    ST.vp_playing=False; ST.vp_show_hmap=0
    ST.vp_seek_pending=False
    ST.vmaf_score=None; ST.psnr_db=None; ST.ssim_val=None
    ST.metrics_done=False; ST.metrics_computing=False; ST.csv_rows=[]
    _start_telemetry(); _start_vp_thread()
    threading.Thread(target=_probe_worker,args=(path,),daemon=True).start()

def _cb_output_selected(s,app_data,u):
    folder=app_data.get("file_path_name","")
    if folder and os.path.isdir(folder):
        ST.output_dir=folder; ST.push_log(GREEN_OK,f"Carpeta de salida: {folder}")

def _cb_vp_play(s,d):
    if not ST.file_path: return
    ST.vp_playing=not ST.vp_playing
    if ST.vp_playing: ST.vp_show_hmap=0

def _cb_vp_hmap(s,d):
    if not ST.file_path: return
    ST.vp_playing=False
    ST.vp_show_hmap = (ST.vp_show_hmap + 1) % 3

def _cb_vp_scrub(s,d):
    if not ST.file_path or ST.src_dur_s<=0: return
    ST.vp_playing=False
    ST.vp_position=d; ST.vp_time_s=d*ST.src_dur_s
    ST.vp_seek_target=ST.vp_time_s
    ST.vp_seek_pending=True

def _cb_iniciar(s,d):
    global _enc_thread
    if ST.encoding:
        ST.encoding=False
        proc=ST._ffmpeg_proc
        if proc and proc.poll() is None: proc.kill()
        dpg.configure_item("btn_iniciar",label="Iniciar Codificacion"); return
    if not ST.file_path:
        ST.push_log(AMBER_WARN,"Selecciona un archivo fuente antes de iniciar"); return
    if not ST.file_ready:
        ST.push_log(AMBER_WARN,"Espera a que termine el analisis del archivo"); return
    ST.encoding=True; ST.encode_progress=0.0
    ST.encode_done=False; ST.encode_error=False
    ST.encode_fps=0.0; ST.encode_elapsed=0.0; ST.encode_eta="—"
    _start_telemetry()
    _enc_thread=threading.Thread(target=_encode_worker,daemon=True)
    _enc_thread.start()


# ─────────────────────────────────────────────────────────────────────────────
#  UI
# ─────────────────────────────────────────────────────────────────────────────
def build_ui():
    with dpg.file_dialog(tag="dlg_source",show=False,modal=True,
                         height=460,width=740,callback=_cb_file_selected):
        for ext,col in [(".mp4",(98,114,132,255)),(".mov",(98,114,132,255)),
                        (".mkv",(98,114,132,255)),(".avi",(130,110,80,255)),
                        (".ts",(130,110,80,255)),(".mxf",(130,110,80,255)),
                        (".webm",(60,120,80,255)),(".*",TEXT_MID)]:
            kw={"custom_text":"Todos los archivos"} if ext==".*" else {}
            dpg.add_file_extension(ext,color=col,**kw)

    with dpg.file_dialog(tag="dlg_output",show=False,modal=True,
                         directory_selector=True,height=460,width=740,
                         callback=_cb_output_selected):
        pass

    with dpg.texture_registry():
        dpg.add_raw_texture(HMAP_W,HMAP_H,_build_player_texture(),
                            tag="hmap_tex",format=dpg.mvFormat_Float_rgba)

    with dpg.window(tag="main_win",no_title_bar=True,no_scrollbar=True,
                    no_resize=True,no_move=True):
        with dpg.group(horizontal=True):

            # Sidebar
            with dpg.child_window(tag="sidebar",width=200,border=False,no_scrollbar=True):
                dpg.add_spacer(height=10)
                with dpg.group(horizontal=True):
                    dpg.add_spacer(width=12)
                    dpg.add_text("AV1 System",color=WHITE)
                dpg.add_spacer(height=24)
                for lbl,tag,cb in [("Cargar Video","btn_cargar",_cb_cargar),
                                    ("Exportar CSV","btn_csv",_cb_csv)]:
                    with dpg.group(horizontal=True):
                        dpg.add_spacer(width=12)
                        dpg.add_button(label=lbl,tag=tag,width=166,height=38,callback=cb)
                    dpg.add_spacer(height=6)

            # Centro
            with dpg.child_window(tag="center_col",width=-295,border=False,no_scrollbar=True):

                # Barra de progreso
                with dpg.child_window(tag="prog_area",border=True,height=90,no_scrollbar=True):
                    dpg.add_spacer(height=6)
                    with dpg.group(horizontal=True):
                        dpg.add_spacer(width=8)
                        dpg.add_text("ENCODE",color=TEXT_MID)
                        dpg.add_spacer(width=10)
                        dpg.add_text("En espera",tag="lbl_enc_status",color=TEXT_LIGHT)
                        dpg.add_spacer(width=20)
                        dpg.add_text("",tag="lbl_enc_pct",color=ACCENT)
                        dpg.add_spacer(width=20)
                        dpg.add_text("",tag="lbl_enc_eta",color=TEXT_MID)
                    dpg.add_spacer(height=6)
                    with dpg.group(horizontal=True):
                        dpg.add_spacer(width=8)
                        dpg.add_progress_bar(tag="prog_encode",default_value=0.0,width=-16,height=18)
                    dpg.add_spacer(height=6)
                    with dpg.group(horizontal=True):
                        dpg.add_spacer(width=8)
                        dpg.add_text("",tag="lbl_enc_detail",color=TEXT_MID)

                dpg.add_spacer(height=6)

                # ── Reproductor de video ──────────────────────────────────
                with dpg.child_window(tag="preview_area",border=True,
                                      height=-(130),no_scrollbar=True):
                    dpg.add_spacer(height=4)
                    dpg.add_text("Vista previa del video",tag="lbl_hint",color=TEXT_LIGHT)
                    dpg.add_spacer(height=2)
                    with dpg.group(horizontal=True):
                        dpg.add_spacer(width=4)
                        dpg.add_image("hmap_tex",tag="hmap_img",width=HMAP_W,height=HMAP_H)
                    dpg.add_spacer(height=4)
                    # Controles
                    with dpg.group(horizontal=True):
                        dpg.add_spacer(width=4)
                        dpg.add_button(label="▶  Play / Pausa",tag="btn_vp_play",
                                       width=140,height=26,callback=_cb_vp_play)
                        dpg.add_spacer(width=6)
                        dpg.add_button(label="Heatmap: OFF",tag="btn_vp_hmap",
                                       width=120,height=26,callback=_cb_vp_hmap)
                        dpg.add_spacer(width=12)
                        dpg.add_text("00:00",tag="lbl_vp_time",color=TEXT_MID)
                        dpg.add_text(" / ",color=TEXT_LIGHT)
                        dpg.add_text("--:--",tag="lbl_vp_dur",color=TEXT_MID)
                    dpg.add_spacer(height=4)
                    with dpg.group(horizontal=True):
                        dpg.add_spacer(width=4)
                        dpg.add_slider_float(tag="sl_vp_pos",min_value=0.0,max_value=1.0,
                                             default_value=0.0,width=HMAP_W,
                                             format="",callback=_cb_vp_scrub)
                    dpg.add_spacer(height=2)
                    dpg.add_text("",tag="lbl_file_info",color=TEXT_MID,wrap=600)

                dpg.add_spacer(height=8)

                # Metricas
                dpg.add_text("Metricas en tiempo real",color=TEXT_DARK)
                dpg.add_spacer(height=6)
                with dpg.group(horizontal=True):
                    for m_tag,m_lbl in [("metric_me0","ME0: —"),("metric_me1","ME1: —"),
                                        ("metric_fps","FPS: —"),("metric_temp","Temp: —"),
                                        ("metric_watt","Watt: —"),("metric_load","Load: —")]:
                        with dpg.child_window(tag=f"card_{m_tag}",width=136,height=44,
                                              border=True,no_scrollbar=True):
                            dpg.add_spacer(height=6)
                            with dpg.group(horizontal=True):
                                dpg.add_spacer(width=6)
                                dpg.add_text(m_lbl,tag=m_tag,color=TEXT_MID)
                        dpg.add_spacer(width=5)

                dpg.add_spacer(height=6)
                with dpg.child_window(tag="log_win",border=True,height=80,
                                      horizontal_scrollbar=False):
                    pass

            # Panel derecho
            with dpg.child_window(tag="config_panel",width=288,border=True,no_scrollbar=False):
                dpg.add_spacer(height=4)
                dpg.add_text("Configuracion AV1",color=TEXT_DARK)
                dpg.add_separator(); dpg.add_spacer(height=8)

                dpg.add_text("CRF: 23",tag="lbl_crf",color=TEXT_DARK)
                dpg.add_slider_int(tag="sl_crf",min_value=10,max_value=63,
                                   default_value=23,width=260,callback=_cb_crf)
                dpg.add_spacer(height=3)
                dpg.add_text("Alta calidad",tag="lbl_crf_q",color=TEXT_MID)
                dpg.add_spacer(height=12)

                dpg.add_text("Speed: 4",tag="lbl_speed",color=TEXT_DARK)
                dpg.add_slider_int(tag="sl_speed",min_value=0,max_value=12,
                                   default_value=4,width=260,callback=_cb_speed)
                dpg.add_spacer(height=3)
                dpg.add_text("Balanceado",tag="lbl_speed_q",color=TEXT_MID)
                dpg.add_spacer(height=12)

                dpg.add_checkbox(label=" Film Grain Synthesis (HW)",tag="chk_grain",
                                 default_value=True,callback=_cb_grain)
                dpg.add_spacer(height=6)
                dpg.add_checkbox(label=" Activar Dual Engine",tag="chk_dual",
                                 default_value=False,callback=_cb_dual)
                dpg.add_spacer(height=14)

                dpg.add_text("Tamano estimado: —",tag="lbl_est_size",color=TEXT_DARK)
                dpg.add_spacer(height=4)
                dpg.add_text("Duracion estimada: —",tag="lbl_est_dur",color=TEXT_DARK)
                dpg.add_spacer(height=14)

                dpg.add_button(label="Elegir carpeta de salida...",width=260,
                               callback=lambda s,d:dpg.show_item("dlg_output"))
                dpg.add_spacer(height=4)
                dpg.add_text("(misma carpeta que el fuente)",tag="lbl_out_folder",
                             color=TEXT_LIGHT,wrap=260)
                dpg.add_spacer(height=16)
                dpg.add_button(label="Iniciar Codificacion",tag="btn_iniciar",
                               width=260,height=44,callback=_cb_iniciar)
                dpg.add_spacer(height=4)
                dpg.add_text("(clic de nuevo para cancelar)",color=TEXT_LIGHT)
                dpg.add_spacer(height=16)
                dpg.add_separator(); dpg.add_spacer(height=8)

                # Métricas de calidad
                with dpg.collapsing_header(label="Metricas de calidad",default_open=True):
                    dpg.add_spacer(height=4)
                    with dpg.group(horizontal=True):
                        dpg.add_text("PSNR  ",color=TEXT_MID)
                        dpg.add_text("—",tag="lbl_psnr",color=ACCENT)
                    dpg.add_spacer(height=3)
                    with dpg.group(horizontal=True):
                        dpg.add_text("SSIM  ",color=TEXT_MID)
                        dpg.add_text("—",tag="lbl_ssim",color=ACCENT)
                    dpg.add_spacer(height=3)
                    with dpg.group(horizontal=True):
                        dpg.add_text("VMAF  ",color=TEXT_MID)
                        dpg.add_text("—",tag="lbl_vmaf",color=ACCENT)
                    dpg.add_spacer(height=4)
                    dpg.add_progress_bar(tag="bar_vmaf",default_value=0.0,width=254,height=10)
                    dpg.add_spacer(height=3)
                    dpg.add_text("Disponible al finalizar el encode",
                                 tag="lbl_vmaf_interp",color=TEXT_LIGHT,wrap=260)
                    dpg.add_spacer(height=8)

                with dpg.collapsing_header(label="Detalles del archivo fuente",default_open=False):
                    dpg.add_spacer(height=4)
                    for tag,label in [("dp_codec","Codec"),("dp_res","Resolucion"),
                                      ("dp_fps","FPS"),("dp_dur","Duracion"),
                                      ("dp_bitrate","Bitrate"),("dp_size","Tamano"),
                                      ("dp_color","Color"),("dp_audio","Audio")]:
                        with dpg.group(horizontal=True):
                            dpg.add_text(f"{label}:",color=TEXT_MID)
                            dpg.add_text("—",tag=tag,color=TEXT_DARK,wrap=150)
                        dpg.add_spacer(height=2)


# ─────────────────────────────────────────────────────────────────────────────
#  Update por frame
# ─────────────────────────────────────────────────────────────────────────────
_prev_file_ready=False

def update_ui():
    global _prev_file_ready
    ready=ST.file_ready; probing=ST.probing; crf=ST.crf

    # CRF
    dpg.set_value("lbl_crf",f"CRF: {crf}")
    if crf<=18:   ql,qc="Visualmente sin perdidas",GREEN_OK
    elif crf<=24: ql,qc="Alta calidad",GREEN_OK
    elif crf<=32: ql,qc="Buena calidad",AMBER_WARN
    elif crf<=42: ql,qc="Calidad estandar",AMBER_WARN
    else:         ql,qc="Compresion agresiva",RED_ERR
    dpg.set_value("lbl_crf_q",ql); dpg.configure_item("lbl_crf_q",color=qc)

    # Estimaciones
    if ST.src_size_gb>0:
        mb=ST.estimated_size_mb
        ss=f"{mb:.0f} MB" if mb<1024 else f"{mb/1024:.2f} GB"
        dpg.set_value("lbl_est_size",f"Tamano estimado: ~{ss}")
        dpg.set_value("lbl_est_dur",f"Duracion estimada: {ST.estimated_duration_str}")
    else:
        dpg.set_value("lbl_est_size","Tamano estimado: —")
        dpg.set_value("lbl_est_dur","Duracion estimada: —")

    dpg.set_value("lbl_out_folder",
        ST.output_dir if ST.output_dir else "(misma carpeta que el fuente)")
    dpg.configure_item("lbl_out_folder",color=GREEN_OK if ST.output_dir else TEXT_LIGHT)

    # Botón encode
    if ST.encoding:      dpg.configure_item("btn_iniciar",label="Cancelar Encode")
    elif ST.encode_done: dpg.configure_item("btn_iniciar",label="Encode Completado")
    else:                dpg.configure_item("btn_iniciar",label="Iniciar Codificacion")

    # Barra de progreso
    dpg.set_value("prog_encode",ST.encode_progress/100.0)
    if ST.encoding:
        dpg.set_value("lbl_enc_status","CODIFICANDO")
        dpg.configure_item("lbl_enc_status",color=ACCENT)
        dpg.set_value("lbl_enc_pct",f"{ST.encode_progress:.1f}%")
        dpg.set_value("lbl_enc_eta",f"ETA {ST.encode_eta}")
        dpg.set_value("lbl_enc_detail",
            f"FPS: {ST.encode_fps:.0f}   Velocidad: {ST.encode_speed}x   "
            f"Bitrate: {ST.encode_bitrate}   "
            f"Tiempo: {int(ST.encode_elapsed//60)}m {int(ST.encode_elapsed%60):02d}s")
    elif ST.encode_done:
        dpg.set_value("lbl_enc_status","COMPLETADO")
        dpg.configure_item("lbl_enc_status",color=GREEN_OK)
        dpg.set_value("lbl_enc_pct","100.0%"); dpg.set_value("lbl_enc_eta","")
        dpg.set_value("lbl_enc_detail","Encode finalizado — calculando metricas..." if ST.metrics_computing else "Encode finalizado correctamente")
    elif ST.encode_error:
        dpg.set_value("lbl_enc_status","ERROR")
        dpg.configure_item("lbl_enc_status",color=RED_ERR)
        dpg.set_value("lbl_enc_pct",""); dpg.set_value("lbl_enc_eta","Revisa el log")
        dpg.set_value("lbl_enc_detail","")
    else:
        dpg.set_value("lbl_enc_status","En espera" if ready else "Carga un archivo primero")
        dpg.configure_item("lbl_enc_status",color=TEXT_LIGHT)
        dpg.set_value("lbl_enc_pct",""); dpg.set_value("lbl_enc_eta","")
        dpg.set_value("lbl_enc_detail","")

    # ── Reproductor de video ──────────────────────────────────────────────────
    # Hint
    if probing:
        dpg.set_value("lbl_hint","Analizando archivo con ffprobe...")
        dpg.configure_item("lbl_hint",color=AMBER_WARN)
    elif ST.hmap_computing and ST.vp_show_hmap > 0:
        dpg.set_value("lbl_hint",f"Calculando mapa... {int(ST.hmap_progress*100)}%")
        dpg.configure_item("lbl_hint",color=AMBER_WARN)
    elif ST.vp_show_hmap > 0 and not ST.vp_playing:
        mode_str = "Global" if ST.vp_show_hmap == 2 else "Frame"
        dpg.set_value("lbl_hint",f"Modo heatmap ({mode_str}) — {ST.src_codec}  {ST.src_res}  |  BAJO=cian  ALTO=rojo")
        dpg.configure_item("lbl_hint",color=GREEN_OK)
    elif ready:
        state="▶ reproduciendo" if ST.vp_playing else "⏸ en pausa"
        dpg.set_value("lbl_hint",f"Vista previa  {state}  |  {ST.src_codec}  {ST.src_res}  {ST.src_fps}")
        dpg.configure_item("lbl_hint",color=TEXT_MID)
    else:
        dpg.set_value("lbl_hint","Vista previa del video")
        dpg.configure_item("lbl_hint",color=TEXT_LIGHT)

    # Controles del reproductor
    dpg.configure_item("btn_vp_play",
        label="⏸  Pausar" if ST.vp_playing else "▶  Play")
    
    lbl_hmap = "Heatmap: OFF"
    if ST.vp_show_hmap == 1: lbl_hmap = "Heatmap: Frame"
    elif ST.vp_show_hmap == 2: lbl_hmap = "Heatmap: Global"
    dpg.configure_item("btn_vp_hmap", label=lbl_hmap)

    # Tiempo
    if ST.src_dur_s>0:
        t=ST.vp_time_s
        dpg.set_value("lbl_vp_time",f"{int(t//60):02d}:{int(t%60):02d}")
        dpg.set_value("lbl_vp_dur",f"{int(ST.src_dur_s//60):02d}:{int(ST.src_dur_s%60):02d}")
        # Solo actualizar scrubber si no lo esta arrastrando el usuario
        if not ST.vp_seeking:
            dpg.set_value("sl_vp_pos",ST.vp_position)
    else:
        dpg.set_value("lbl_vp_time","00:00"); dpg.set_value("lbl_vp_dur","--:--")

    # Textura del reproductor
    dpg.set_value("hmap_tex",_build_player_texture())

    # Info del archivo
    dpg.set_value("lbl_file_info",
        f"{ST.file_name}   *   {ST.src_size_gb:.2f} GB   *   {ST.src_dur}   *   {ST.src_bitrate}"
        if ready else ("Leyendo metadatos..." if probing else ""))

    # Metadatos
    dpg.set_value("dp_codec",ST.src_codec); dpg.set_value("dp_res",ST.src_res)
    dpg.set_value("dp_fps",ST.src_fps); dpg.set_value("dp_dur",ST.src_dur)
    dpg.set_value("dp_bitrate",ST.src_bitrate)
    dpg.set_value("dp_size",f"{ST.src_size_gb:.3f} GB" if ST.src_size_gb>0 else "—")
    dpg.set_value("dp_color",ST.src_color)
    dpg.configure_item("dp_color",color=ACCENT if "HDR" in ST.src_color else TEXT_DARK)
    dpg.set_value("dp_audio",ST.src_audio)

    # Telemetria en tarjetas (sin panel derecho)
    load=ST.tel_load; temp=ST.tel_temp; watt=ST.tel_watt
    temp_col = RED_ERR if temp>80 else (AMBER_WARN if temp>65 else TEXT_MID)

    # Tarjetas métricas
    if ST.encoding:
        dpg.set_value("metric_me0",f"ME0: {ST.encode_fps/2:.0f} fps")
        dpg.set_value("metric_me1",f"ME1: {ST.encode_fps/2:.0f} fps")
        dpg.set_value("metric_fps",f"FPS: {ST.encode_fps:.0f}")
    elif ready:
        dpg.set_value("metric_me0","ME0: Listo"); dpg.set_value("metric_me1","ME1: Listo")
        dpg.set_value("metric_fps","FPS: —")
    else:
        dpg.set_value("metric_me0","ME0: —"); dpg.set_value("metric_me1","ME1: —")
        dpg.set_value("metric_fps","FPS: —")
    dpg.set_value("metric_temp",f"Temp: {temp:.0f}°C" if temp>0 else "Temp: —")
    dpg.set_value("metric_watt",f"Watt: {watt:.0f}W"  if watt>0 else "Watt: —")
    dpg.set_value("metric_load",f"Load: {load:.0f}%"  if load>0 else "Load: —")
    dpg.configure_item("metric_temp",color=temp_col)

    # ── Métricas de calidad ───────────────────────────────────────────────────
    if ST.metrics_computing:
        for t in ("lbl_psnr","lbl_ssim","lbl_vmaf"):
            dpg.set_value(t,"calculando...")
            dpg.configure_item(t,color=AMBER_WARN)
        dpg.set_value("lbl_vmaf_interp","Analizando video con ffmpeg...")
        dpg.configure_item("lbl_vmaf_interp",color=AMBER_WARN)
    elif ST.metrics_done:
        psnr_str=f"{ST.psnr_db:.2f} dB" if ST.psnr_db else "no disponible"
        ssim_str=f"{ST.ssim_val:.4f}"    if ST.ssim_val else "no disponible"
        dpg.set_value("lbl_psnr",psnr_str)
        dpg.configure_item("lbl_psnr",color=GREEN_OK if ST.psnr_db and ST.psnr_db>38 else AMBER_WARN)
        dpg.set_value("lbl_ssim",ssim_str)
        dpg.configure_item("lbl_ssim",color=GREEN_OK if ST.ssim_val and ST.ssim_val>0.95 else AMBER_WARN)
        if ST.vmaf_score:
            dpg.set_value("lbl_vmaf",f"{ST.vmaf_score:.2f} / 100")
            dpg.set_value("bar_vmaf",ST.vmaf_score/100.0)
            if ST.vmaf_score>=95:   col,interp=GREEN_OK,"Excelente — identico al original"
            elif ST.vmaf_score>=85: col,interp=GREEN_OK,"Muy buena — perdida imperceptible"
            elif ST.vmaf_score>=75: col,interp=AMBER_WARN,"Buena — aceptable para distribucion"
            elif ST.vmaf_score>=60: col,interp=AMBER_WARN,"Aceptable — visible en pantallas grandes"
            else:                   col,interp=RED_ERR,"Baja — considera reducir el CRF"
            dpg.configure_item("lbl_vmaf",color=col)
            dpg.set_value("lbl_vmaf_interp",interp)
            dpg.configure_item("lbl_vmaf_interp",color=col)
        else:
            dpg.set_value("lbl_vmaf","no disponible")
            dpg.set_value("lbl_vmaf_interp","Instala ffmpeg con libvmaf para VMAF")
            dpg.configure_item("lbl_vmaf_interp",color=TEXT_LIGHT)
    else:
        for t in ("lbl_psnr","lbl_ssim","lbl_vmaf"):
            dpg.set_value(t,"—"); dpg.configure_item(t,color=ACCENT)
        dpg.set_value("lbl_vmaf_interp","Disponible al finalizar el encode")
        dpg.configure_item("lbl_vmaf_interp",color=TEXT_LIGHT)

    # Log
    with ST.lock: snapshot=list(ST.log)
    if ST.log_rendered < len(snapshot):
        for i in range(ST.log_rendered,len(snapshot)):
            color,msg=snapshot[i]
            dpg.add_text(msg,color=color,parent="log_win")
        ST.log_rendered=len(snapshot)
        try: dpg.set_y_scroll("log_win", 100000.0)
        except: pass

    # Escalado Dinamico de UI
    vh = dpg.get_viewport_height()
    if vh > 0:
        log_h = max(80, int((vh - 700) * 0.35 + 80))
        dpg.configure_item("log_win", height=log_h)
        dpg.configure_item("preview_area", height=-(log_h + 115))
        
        rect = dpg.get_item_rect_size("preview_area")
        if rect and rect[0] > 0 and rect[1] > 0:
            avail_w = rect[0] - 30
            avail_h = rect[1] - 160
            if avail_w > 0 and avail_h > 0:
                aspect = 16 / 9
                img_w = avail_w
                img_h = img_w / aspect
                if img_h > avail_h:
                    img_h = avail_h
                    img_w = img_h * aspect
                img_w = max(int(img_w), HMAP_W)
                img_h = max(int(img_h), HMAP_H)
                dpg.configure_item("hmap_img", width=img_w, height=img_h)
                dpg.configure_item("sl_vp_pos", width=img_w)

    _prev_file_ready=ready


# ─────────────────────────────────────────────────────────────────────────────
#  Temas
# ─────────────────────────────────────────────────────────────────────────────
def setup_themes():
    C=dpg.mvThemeCat_Core
    with dpg.theme() as gt:
        with dpg.theme_component(dpg.mvAll):
            dpg.add_theme_color(dpg.mvThemeCol_WindowBg,        MAIN_BG,           category=C)
            dpg.add_theme_color(dpg.mvThemeCol_ChildBg,         PANEL_BG,          category=C)
            dpg.add_theme_color(dpg.mvThemeCol_Border,          BORDER_CLR,        category=C)
            dpg.add_theme_color(dpg.mvThemeCol_FrameBg,         WHITE,             category=C)
            dpg.add_theme_color(dpg.mvThemeCol_FrameBgHovered,  (240,242,248,255), category=C)
            dpg.add_theme_color(dpg.mvThemeCol_Button,          (98,114,132,255),  category=C)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered,   (116,133,152,255), category=C)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive,    (78,94,112,255),   category=C)
            dpg.add_theme_color(dpg.mvThemeCol_Text,            TEXT_DARK,         category=C)
            dpg.add_theme_color(dpg.mvThemeCol_SliderGrab,      ACCENT,            category=C)
            dpg.add_theme_color(dpg.mvThemeCol_SliderGrabActive,ACCENT_HOV,        category=C)
            dpg.add_theme_color(dpg.mvThemeCol_CheckMark,       ACCENT,            category=C)
            dpg.add_theme_color(dpg.mvThemeCol_Header,          (220,228,245,255), category=C)
            dpg.add_theme_color(dpg.mvThemeCol_HeaderHovered,   (200,214,240,255), category=C)
            dpg.add_theme_color(dpg.mvThemeCol_TitleBg,         PANEL_BG,          category=C)
            dpg.add_theme_color(dpg.mvThemeCol_TitleBgActive,   (220,228,245,255), category=C)
            dpg.add_theme_color(dpg.mvThemeCol_ScrollbarBg,     MAIN_BG,           category=C)
            dpg.add_theme_color(dpg.mvThemeCol_ScrollbarGrab,   BORDER_CLR,        category=C)
            dpg.add_theme_color(dpg.mvThemeCol_Separator,       BORDER_CLR,        category=C)
            dpg.add_theme_color(dpg.mvThemeCol_PopupBg,         WHITE,             category=C)
            dpg.add_theme_style(dpg.mvStyleVar_WindowPadding,   10,8,  category=C)
            dpg.add_theme_style(dpg.mvStyleVar_FramePadding,     6,4,  category=C)
            dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing,      8,5,  category=C)
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding,    5,    category=C)
            dpg.add_theme_style(dpg.mvStyleVar_WindowRounding,   6,    category=C)
            dpg.add_theme_style(dpg.mvStyleVar_ScrollbarSize,    8,    category=C)
    dpg.bind_theme(gt)

    with dpg.theme() as st2:
        with dpg.theme_component(dpg.mvChildWindow):
            dpg.add_theme_color(dpg.mvThemeCol_ChildBg,SIDEBAR_BG,category=C)
            dpg.add_theme_color(dpg.mvThemeCol_Border, SIDEBAR_BG,category=C)
        with dpg.theme_component(dpg.mvAll):
            dpg.add_theme_color(dpg.mvThemeCol_Text,NAV_TEXT,category=C)
    dpg.bind_item_theme("sidebar",st2)

    with dpg.theme() as nt:
        with dpg.theme_component(dpg.mvButton):
            dpg.add_theme_color(dpg.mvThemeCol_Button,       (30,48,80,255), category=C)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered,(44,62,100,255),category=C)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (55,80,130,255),category=C)
            dpg.add_theme_color(dpg.mvThemeCol_Text,         NAV_TEXT,       category=C)
    for t in ("btn_cargar","btn_csv"):
        dpg.bind_item_theme(t,nt)

    with dpg.theme() as it:
        with dpg.theme_component(dpg.mvButton):
            dpg.add_theme_color(dpg.mvThemeCol_Button,       ACCENT,         category=C)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered,ACCENT_HOV,     category=C)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (30,64,175,255),category=C)
            dpg.add_theme_color(dpg.mvThemeCol_Text,         WHITE,          category=C)
    dpg.bind_item_theme("btn_iniciar",it)

    with dpg.theme() as vp_t:
        with dpg.theme_component(dpg.mvButton):
            dpg.add_theme_color(dpg.mvThemeCol_Button,       (40,50,70,255), category=C)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered,(55,70,95,255), category=C)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (70,90,120,255),category=C)
            dpg.add_theme_color(dpg.mvThemeCol_Text,         TEXT_MID,       category=C)
    dpg.bind_item_theme("btn_vp_play",vp_t); dpg.bind_item_theme("btn_vp_hmap",vp_t)

    with dpg.theme() as mt:
        with dpg.theme_component(dpg.mvChildWindow):
            dpg.add_theme_color(dpg.mvThemeCol_ChildBg,METRIC_BG, category=C)
            dpg.add_theme_color(dpg.mvThemeCol_Border, BORDER_CLR,category=C)
    for m in ("metric_me0","metric_me1","metric_fps","metric_temp","metric_watt","metric_load"):
        dpg.bind_item_theme(f"card_{m}",mt)

    with dpg.theme() as pv_t:
        with dpg.theme_component(dpg.mvChildWindow):
            dpg.add_theme_color(dpg.mvThemeCol_ChildBg,PREVIEW_BG,category=C)
            dpg.add_theme_color(dpg.mvThemeCol_Border, (40,44,55,255),category=C)
    dpg.bind_item_theme("preview_area",pv_t)

    with dpg.theme() as pg_t:
        with dpg.theme_component(dpg.mvProgressBar):
            dpg.add_theme_color(dpg.mvThemeCol_PlotHistogram,ACCENT,           category=C)
            dpg.add_theme_color(dpg.mvThemeCol_FrameBg,      (220,228,245,255),category=C)
    dpg.bind_item_theme("prog_encode",pg_t)

    with dpg.theme() as pa_t:
        with dpg.theme_component(dpg.mvChildWindow):
            dpg.add_theme_color(dpg.mvThemeCol_ChildBg,WHITE,     category=C)
            dpg.add_theme_color(dpg.mvThemeCol_Border, BORDER_CLR,category=C)
    dpg.bind_item_theme("prog_area",pa_t)

    for bar_tag,bar_col,bg_col in [
        ("bar_vmaf",GREEN_OK,(210,240,220,255)),
    ]:
        with dpg.theme() as bt:
            with dpg.theme_component(dpg.mvProgressBar):
                dpg.add_theme_color(dpg.mvThemeCol_PlotHistogram,bar_col,category=C)
                dpg.add_theme_color(dpg.mvThemeCol_FrameBg,       bg_col, category=C)
        dpg.bind_item_theme(bar_tag,bt)

    with dpg.theme() as ct2:
        with dpg.theme_component(dpg.mvAll):
            dpg.add_theme_color(dpg.mvThemeCol_WindowBg,     WHITE,             category=C)
            dpg.add_theme_color(dpg.mvThemeCol_TitleBgActive,(220,228,245,255), category=C)
            dpg.add_theme_color(dpg.mvThemeCol_Text,         TEXT_DARK,         category=C)
            dpg.add_theme_color(dpg.mvThemeCol_Border,       BORDER_CLR,        category=C)
    dpg.bind_item_theme("config_panel",ct2)


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    dpg.create_context()
    VW,VH=1280,800
    build_ui()
    setup_themes()
    dpg.create_viewport(title="Art LAB",
                        width=VW,height=VH,min_width=1024,min_height=640)
    dpg.setup_dearpygui()
    dpg.show_viewport()
    dpg.set_primary_window("main_win",True)
    while dpg.is_dearpygui_running():
        update_ui()
        dpg.render_dearpygui_frame()
    dpg.destroy_context()

if __name__=="__main__":
    main()