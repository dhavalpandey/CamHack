// Raw microphone recorder -> 16 kHz mono WAV.
// Browser audio processing (echo cancellation, noise suppression, auto gain) is switched off,
// because it removes exactly the background sounds the location engine needs.

const WORKLET = `
class Tap extends AudioWorkletProcessor {
  process(inputs) {
    const ch = inputs[0] && inputs[0][0]
    if (ch) this.port.postMessage(ch.slice(0))
    return true
  }
}
registerProcessor('tap', Tap)
`

export class Recorder {
  constructor() {
    this.ctx = null
    this.stream = null
    this.node = null
    this.chunks = null
  }

  get ready() { return !!this.ctx }

  async init() {
    if (this.ctx) return
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
      video: false,
    })
    this.ctx = new (window.AudioContext || window.webkitAudioContext)()
    const url = URL.createObjectURL(new Blob([WORKLET], { type: 'application/javascript' }))
    await this.ctx.audioWorklet.addModule(url)
    const src = this.ctx.createMediaStreamSource(this.stream)
    this.node = new AudioWorkletNode(this.ctx, 'tap')
    this.node.port.onmessage = (e) => { if (this.chunks) this.chunks.push(e.data) }
    src.connect(this.node)
    // Keep the graph alive without making sound.
    const mute = this.ctx.createGain()
    mute.gain.value = 0
    this.node.connect(mute).connect(this.ctx.destination)
  }

  // Records `seconds` of audio. Returns { blob, startTimeMs, durationS, level }.
  async record(seconds, onProgress) {
    await this.init()
    if (this.ctx.state === 'suspended') await this.ctx.resume()
    this.chunks = []
    const startTimeMs = Date.now()
    const t0 = performance.now()
    await new Promise((resolve) => {
      const tick = () => {
        const el = (performance.now() - t0) / 1000
        onProgress && onProgress(Math.min(1, el / seconds))
        if (el >= seconds) resolve()
        else setTimeout(tick, 200)
      }
      tick()
    })
    const chunks = this.chunks
    this.chunks = null
    const n = chunks.reduce((a, c) => a + c.length, 0)
    const pcm = new Float32Array(n)
    let off = 0
    for (const c of chunks) { pcm.set(c, off); off += c.length }
    const resampled = await resample(pcm, this.ctx.sampleRate, 16000)
    let peak = 0
    for (let i = 0; i < resampled.length; i++) peak = Math.max(peak, Math.abs(resampled[i]))
    return { blob: encodeWav(resampled, 16000), startTimeMs, durationS: resampled.length / 16000, level: peak }
  }
}

async function resample(pcm, fromRate, toRate) {
  if (fromRate === toRate) return pcm
  const len = Math.max(1, Math.round(pcm.length * toRate / fromRate))
  const off = new OfflineAudioContext(1, len, toRate)
  const buf = off.createBuffer(1, pcm.length, fromRate)
  buf.copyToChannel(pcm, 0)
  const src = off.createBufferSource()
  src.buffer = buf
  src.connect(off.destination)
  src.start()
  const out = await off.startRendering()
  return out.getChannelData(0)
}

export function encodeWav(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2)
  const v = new DataView(buffer)
  const w = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)) }
  w(0, 'RIFF'); v.setUint32(4, 36 + samples.length * 2, true); w(8, 'WAVE')
  w(12, 'fmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true)
  v.setUint32(24, sampleRate, true); v.setUint32(28, sampleRate * 2, true); v.setUint16(32, 2, true)
  v.setUint16(34, 16, true); w(36, 'data'); v.setUint32(40, samples.length * 2, true)
  let o = 44
  for (let i = 0; i < samples.length; i++, o += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]))
    v.setInt16(o, s < 0 ? s * 0x8000 : s * 0x7fff, true)
  }
  return new Blob([v], { type: 'audio/wav' })
}

// Keeps the phone screen on (recording stops if the browser is backgrounded).
export async function keepAwake() {
  try {
    if ('wakeLock' in navigator) return await navigator.wakeLock.request('screen')
  } catch { /* not supported or denied */ }
  return null
}

// Decode any audio file the browser understands (m4a/AAC, mp3, wav, ogg, flac…) into a 16 kHz mono WAV.
// Returns { blob, durationS, level } or throws if the browser cannot decode it.
export async function fileToWav(file) {
  const buf = await file.arrayBuffer()
  const Ctx = window.AudioContext || window.webkitAudioContext
  const ctx = new Ctx()
  let audio
  try {
    audio = await new Promise((resolve, reject) => {
      const p = ctx.decodeAudioData(buf.slice(0), resolve, reject)
      if (p && p.then) p.then(resolve, reject)
    })
  } finally {
    ctx.close && ctx.close()
  }
  // mix to mono
  const n = audio.length
  const mono = new Float32Array(n)
  for (let c = 0; c < audio.numberOfChannels; c++) {
    const d = audio.getChannelData(c)
    for (let i = 0; i < n; i++) mono[i] += d[i] / audio.numberOfChannels
  }
  const out = await resample(mono, audio.sampleRate, 16000)
  let peak = 0
  for (let i = 0; i < out.length; i++) peak = Math.max(peak, Math.abs(out[i]))
  return { blob: encodeWav(out, 16000), durationS: out.length / 16000, level: peak }
}
