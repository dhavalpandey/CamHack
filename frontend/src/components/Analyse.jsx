import { useEffect, useState } from 'react'
import { api } from '../api'
import { Recorder, fileToWav } from '../recorder'
import CuePanel from './CuePanel'
import GameMap from './GameMap'

const WHEN = [
  ['file', "At the file's timestamp"],
  ['now', 'Just now (last 2 minutes)'],
  ['unknown', "I don't know (skip plane matching)"],
]

export default function Analyse({ onLeave }) {
  const [center, setCenter] = useState([52.2053, 0.1218])
  const [radius, setRadius] = useState(1000)
  const [file, setFile] = useState(null)
  const [when, setWhen] = useState('file')
  const [demoMap, setDemoMap] = useState(false)
  const [stage, setStage] = useState('')
  const [t0, setT0] = useState(0)
  const [elapsed, setElapsed] = useState(0)
  const [res, setRes] = useState(null)
  const [err, setErr] = useState('')
  const [audioUrl, setAudioUrl] = useState('')
  const busy = !!stage

  useEffect(() => {
    if (!busy) return
    const t = setInterval(() => setElapsed(Math.round((Date.now() - t0) / 1000)), 500)
    return () => clearInterval(t)
  }, [busy, t0])

  const send = async (blob, startMs) => {
    setStage('Fetching the map and live aircraft, then analysing…')
    const r = await api.analyse(blob, center[0], center[1], radius, demoMap, startMs)
    setRes(r)
  }

  const runFile = async () => {
    setErr(''); setRes(null); setT0(Date.now()); setElapsed(0)
    try {
      setStage('Decoding audio in the browser…')
      let blob = file
      let dur = null
      try {
        const w = await fileToWav(file)
        blob = w.blob
        dur = w.durationS
      } catch {
        // The browser could not decode it: send the original and let the server (ffmpeg) try.
      }
      setAudioUrl(URL.createObjectURL(blob))
      let startMs
      if (when === 'file' && file.lastModified) startMs = file.lastModified - (dur || 0) * 1000
      else if (when === 'now') startMs = Date.now() - (dur || 30) * 1000
      else startMs = Date.now() - 3 * 3600 * 1000            // "unknown": old enough that planes are skipped
      await send(blob, startMs)
    } catch (e) { setErr(e.message) } finally { setStage('') }
  }

  const recordHere = async () => {
    setErr(''); setRes(null); setT0(Date.now()); setElapsed(0)
    try {
      const rec = new Recorder()
      setStage('Recording 30 s, keep still…')
      const out = await rec.record(30, (p) => setStage(`Recording… ${Math.round(p * 30)} / 30 s`))
      setAudioUrl(URL.createObjectURL(out.blob))
      await send(out.blob, out.startTimeMs)
    } catch (e) { setErr(e.message) } finally { setStage('') }
  }

  const round = res && { index: 1, status: 'done', reason: 'upload', cues: res.cues, radius50_m: res.radius50_m, hotspots: res.hotspots }
  return (
    <div className="game">
      <div className="topbar">
        <div><b>Where was this recorded?</b></div>
        <div className="muted small">Click the map to set the search area, then upload audio or record 30 s.</div>
        <button className="link" onClick={onLeave}>Home</button>
      </div>
      <div className="play">
        <div className="map-wrap">
          <GameMap center={center} radiusM={radius} layers={res?.layers} cells={res?.cells} cellM={res?.cell_m}
            hotspots={res?.hotspots || []} fitKey={`${center}${radius}`}
            onMapClick={(a, b) => { if (!busy) { setCenter([a, b]); setRes(null) } }} />
          {busy && <div className="toast">{stage} {elapsed}s</div>}
        </div>
        <aside className="side">
          <div className="card">
            <label>Search radius: {radius} m<input type="range" min={300} max={2500} step={50} value={radius} disabled={busy}
              onChange={(e) => setRadius(+e.target.value)} /></label>
            <label>Audio file (wav, m4a, mp3, ogg…)<input type="file" accept="audio/*,.wav,.m4a,.mp3,.ogg,.flac,.aac,.caf"
              disabled={busy} onChange={(e) => { setFile(e.target.files[0]); setRes(null) }} /></label>
            <label>When was it recorded?
              <select value={when} onChange={(e) => setWhen(e.target.value)} disabled={busy}>
                {WHEN.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
              </select>
            </label>
            <label className="check"><input type="checkbox" checked={demoMap} disabled={busy}
              onChange={(e) => setDemoMap(e.target.checked)} /> use the synthetic demo town instead of OpenStreetMap</label>
            <div className="row">
              <button className="primary" disabled={!file || busy} onClick={runFile}>Analyse file</button>
              <button disabled={busy} onClick={recordHere}>Record 30 s here</button>
            </div>
            <p className="muted small">Plane matching uses live flight data, so it works for recordings from the last
              ~2 minutes (or up to 1 hour with OpenSky credentials). The first analysis of an area downloads its map
              (10–40 s); repeats are instant.</p>
            {err && <p className="error">{err}</p>}
          </div>
          {res && (
            <div className="card">
              <h4>Result</h4>
              <p className="small">Best guess: <b>{res.best_lat.toFixed(5)}, {res.best_lon.toFixed(5)}</b>
                {' '}(<a href={`https://www.openstreetmap.org/?mlat=${res.best_lat}&mlon=${res.best_lon}#map=18/${res.best_lat}/${res.best_lon}`}
                  target="_blank" rel="noreferrer">open map</a>)</p>
              {res.hotspots?.length > 0 && (
                <ol className="small">{res.hotspots.map((h, i) => (
                  <li key={i}>{h.lat.toFixed(5)}, {h.lon.toFixed(5)}: <b>{Math.round(h.share * 100)}%</b> of the probability</li>))}</ol>
              )}
              <p className="muted small">Overall spread: 50% within {Math.round(res.radius50_m)} m of the best guess.</p>
              <p className="muted small">Audio: {res.audio?.duration_s}s ({res.audio?.decoder}) · map: {res.map?.source}
                {res.map?.features ? ` (${Object.values(res.map.features).reduce((a, b) => a + b, 0)} features)` : ''} ·
                took {Object.values(res.stages || {}).reduce((a, b) => a + b, 0).toFixed(1)}s</p>
              {res.notes?.length > 0 && <ul className="small notes">{res.notes.map((n, i) => <li key={i}>{n}</li>)}</ul>}
              {audioUrl && <audio controls src={audioUrl} />}
            </div>
          )}
          {res && <div className="card"><CuePanel round={round} /></div>}
        </aside>
      </div>
    </div>
  )
}
