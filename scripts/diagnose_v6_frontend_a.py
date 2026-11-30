"""Synthetic-only investigation of the V6 live inference contract; no corpus reads."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import platform
import urllib.request
import uuid

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--url', default='http://127.0.0.1:8770')
    args = parser.parse_args()
    app = Path(__file__).resolve().parents[1] / 'live_v60'
    spec = importlib.util.spec_from_file_location('v6_runtime_under_review', app / 'server.py')
    runtime = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    report = {'versions': {'python': platform.python_version(), 'torch': torch.__version__,
                          'numpy': np.__version__, 'librosa': librosa.__version__},
              'code_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in (app / 'server.py', app / 'app.js', app / 'audio-capture-worklet.js')},
              'model': runtime.MODEL_INFO, 'feature_parity': [], 'duration_sensitivity': [],
              'gain_sensitivity': [], 'http': []}
    # Independent WAV decode and feature construction, following the available notebook.
    for rate in (16000, 44100, 48000):
        rng = np.random.default_rng(701)
        signal = rng.normal(0, .01, round(rate * .496)).astype(np.float32)
        wav = io.BytesIO()
        sf.write(wav, signal, rate, format='WAV', subtype='FLOAT'); wav.seek(0)
        decoded, _ = librosa.load(wav, sr=16000, mono=True)
        mel = librosa.feature.melspectrogram(y=decoded, sr=16000, n_fft=1024,
                                            hop_length=256, n_mels=64, power=2.)
        db = librosa.power_to_db(mel, ref=np.max).astype(np.float32)
        reference = F.interpolate(torch.from_numpy(db)[None, None], size=(64,128),
                                  mode='bilinear', align_corners=False)
        reference = (reference - runtime.FEATURE_MEAN) / runtime.FEATURE_STD
        actual = runtime.make_features_from_mono(signal, rate)
        error = float((actual-reference).abs().max())
        assert error < 1e-5, (rate, error)
        with torch.inference_mode():
            expected_logit = float(runtime.MODEL(reference).item())
        result = runtime.score_mono(signal, rate)
        assert abs(expected_logit-result['logit']) < 1e-5
        report['feature_parity'].append({'sample_rate': rate, 'max_abs_feature_error': error,
                                        'max_abs_logit_error': abs(expected_logit-result['logit'])})
    rate = 48000
    # These are artificial signals, not examples of drone or real ambient recordings.
    for seconds in (.496, 3., 10.):
        t = np.arange(round(rate*seconds))/rate
        rng = np.random.default_rng(17)
        signals = {'white_noise': rng.normal(0,.003,len(t)),
                   'hum_120hz': .003*np.sin(2*np.pi*120*t),
                   'harmonic_hum': sum(.003/k*np.sin(2*np.pi*120*k*t) for k in range(1,9))}
        for name, signal in signals.items():
            result = runtime.score_mono(signal.astype(np.float32), rate)
            report['duration_sensitivity'].append({'signal':name, 'seconds':seconds,
                'logit':result['logit'], 'sigmoid_score':result['probability']})
    base = np.random.default_rng(44).normal(0,1,23808).astype(np.float32)
    for dbfs in (-20,-40,-60,-79):
        signal = base * 10**(dbfs/20)
        result=runtime.score_mono(signal, rate)
        report['gain_sensitivity'].append({'rms_scale_dbfs':dbfs,'logit':result['logit'],
                                            'sigmoid_score':result['probability']})
    def post(path, payload=None, body=None, headers=None):
        request=urllib.request.Request(args.url+path,
            data=json.dumps(payload).encode() if payload is not None else body,
            headers=headers or {'Content-Type':'application/json'},method='POST')
        with urllib.request.urlopen(request,timeout=20) as response:return json.load(response)
    with urllib.request.urlopen(args.url+'/api/health',timeout=10) as response:
        health=json.load(response)
    assert health['checkpoint_sha256'] == runtime.CHECKPOINT_SHA256
    http_noise = np.random.default_rng(44).normal(0,1,24000).astype(np.float32)
    for name, signal in [('zero',np.zeros(24000,dtype=np.float32)),('noise',http_noise)]:
        sid=str(uuid.uuid4()); session=post('/api/session/start',{'session_id':sid})
        headers={'Content-Type':'application/octet-stream','X-Sample-Rate':str(rate),
                 'X-Session-ID':sid,'X-Session-Token':session['owner_token'],
                 'X-Chunk-Sequence':'0','X-Source-Frame':'0'}
        result=post('/api/audio',body=signal.astype('<f4').tobytes(),headers=headers)
        if name=='zero':
            assert result['status']=='standby' and result['raw_score'] is None
        else:
            direct=runtime.score_mono(signal[-23808:],rate)
            assert abs(direct['logit']-result['raw_score']) < 1e-5
            assert abs(result['probability']-1/(1+np.exp(-result['raw_score']))) < 1e-7
        report['http'].append({'signal':name,**{k:result.get(k) for k in
           ('status','reason','raw_score','probability','threshold','drone','window_seconds')}})
        post('/api/session/stop',{'session_id':sid,'owner_token':session['owner_token']})
    report['normalization']={'mean':runtime.FEATURE_MEAN,'std':runtime.FEATURE_STD,
                             'model_eval':not runtime.MODEL.training}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
