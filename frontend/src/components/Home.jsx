import { useEffect, useState } from 'react'
import { api } from '../api'
import GameMap from './GameMap'

const CAMBRIDGE = [52.2053, 0.1218]

export default function Home({ onSession }) {
  const params = new URLSearchParams(location.search)
  const [tab, setTab] = useState(params.get('join') ? 'join' : 'join')
  const [health, setHealth] = useState(null)
  useEffect(() => { api.health().then(setHealth).catch(() => setHealth({ ok: false })) }, [])

  return (
    <div className="home">
      <header className="hero">
        <div className="logo">((•)) Echo X</div>
        <p className="tagline">Scotland Yard by sound. The hider only ever sends background audio. Planes, buses, bells,
          crossings, water and a dozen other cues, checked against live public data, give them away, but always a little late.</p>
        {health && !health.ok && <p className="error">Backend not reachable. Is the Python server running on port 8000?</p>}
      </header>
      <nav className="tabs">
        {[['join', 'Join a game'], ['create', 'Create a game'], ['simulate', 'Instant simulation'], ['analyse', 'Analyse a recording']]
          .map(([k, label]) => <button key={k} className={tab === k ? 'on' : ''} onClick={() => setTab(k)}>{label}</button>)}
      </nav>
      {tab === 'join' && <Join onSession={onSession} initialCode={params.get('join') || ''} />}
      {tab === 'create' && <Create onSession={onSession} />}
      {tab === 'simulate' && <Simulate onSession={onSession} />}
      {tab === 'analyse' && <div className="card"><p>Upload any WAV and see where in a chosen area it was probably recorded.</p>
        <button className="primary" onClick={() => onSession({ view: 'analyse' })}>Open the analyser</button></div>}
      {health && health.ok && (
        <p className="muted small">Server OK · OpenSky {health.opensky_auth ? 'authenticated' : 'anonymous'} ·
          live buses {health.bods ? 'on' : 'off (no BODS key)'}{health.offline ? ' · OFFLINE mode' : ''}</p>
      )}
    </div>
  )
}

function Join({ onSession, initialCode }) {
  const [code, setCode] = useState(initialCode)
  const [name, setName] = useState(localStorage.getItem('echox-name') || '')
  const [role, setRole] = useState('catcher')
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  const join = async () => {
    setErr(''); setBusy(true)
    try {
      localStorage.setItem('echox-name', name)
      const g = await api.byCode(code)
      const r = await api.join(g.id, name || role, role)
      onSession({ view: 'game', gameId: g.id, playerId: r.player.id, token: r.token, role })
    } catch (e) { setErr(e.message) } finally { setBusy(false) }
  }
  return (
    <div className="card">
      <label>Game code<input value={code} onChange={(e) => setCode(e.target.value.toUpperCase())} placeholder="e.g. K7Q2M" maxLength={5} /></label>
      <label>Your name<input value={name} onChange={(e) => setName(e.target.value)} placeholder="Name" /></label>
      <div className="roles">
        <button className={role === 'catcher' ? 'on' : ''} onClick={() => setRole('catcher')}>👮 Catcher</button>
        <button className={role === 'hider' ? 'on' : ''} onClick={() => setRole('hider')}>🕵 Hider (Mr X)</button>
      </div>
      <p className="muted small">{role === 'hider'
        ? 'Your phone records background sound when asked and shares your GPS with the server only (never with catchers).'
        : 'You see a delayed cloud of where the hider might be. Get within 40 m and press Catch.'}</p>
      {err && <p className="error">{err}</p>}
      <button className="primary" disabled={!code || busy} onClick={join}>{busy ? 'Joining…' : 'Join'}</button>
    </div>
  )
}

function Create({ onSession }) {
  const [center, setCenter] = useState(CAMBRIDGE)
  const [radius, setRadius] = useState(1000)
  const [interval, setIntervalS] = useState(240)
  const [duration, setDuration] = useState(45)
  const [demo, setDemo] = useState(true)
  const [name, setName] = useState('Echo X')
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  const useMine = () => navigator.geolocation?.getCurrentPosition(
    (p) => setCenter([p.coords.latitude, p.coords.longitude]), (e) => setErr(e.message))
  const create = async () => {
    setErr(''); setBusy(true)
    try {
      const r = await api.createGame({
        name, lat: center[0], lon: center[1], radius_m: radius, reveal_interval_s: demo ? Math.min(interval, 120) : interval,
        duration_min: duration, demo,
      })
      onSession({ view: 'game', gameId: r.game.id, hostToken: r.host_token, role: 'host' })
    } catch (e) { setErr(e.message) } finally { setBusy(false) }
  }
  return (
    <div className="card">
      <label>Game name<input value={name} onChange={(e) => setName(e.target.value)} /></label>
      <p className="small">Play zone: click the map to move the centre.</p>
      <div className="map-small">
        <GameMap center={center} radiusM={radius} fitKey={`${center}${radius}`} onMapClick={(a, b) => setCenter([a, b])} />
      </div>
      <button className="link" onClick={useMine}>Use my location</button>
      <label>Radius: {radius} m<input type="range" min={300} max={2500} step={50} value={radius} onChange={(e) => setRadius(+e.target.value)} /></label>
      <label>Timer reveal every: {Math.round(interval / 60 * 10) / 10} min<input type="range" min={60} max={600} step={30} value={interval} onChange={(e) => setIntervalS(+e.target.value)} /></label>
      <label>Game length: {duration} min<input type="range" min={5} max={120} step={5} value={duration} onChange={(e) => setDuration(+e.target.value)} /></label>
      <label className="check"><input type="checkbox" checked={demo} onChange={(e) => setDemo(e.target.checked)} />
        Demo mode: simulated town, traffic and hider (works indoors and offline; catchers can catch by tapping the map)</label>
      {err && <p className="error">{err}</p>}
      <button className="primary" disabled={busy} onClick={create}>{busy ? 'Creating…' : 'Create game'}</button>
    </div>
  )
}

function Simulate({ onSession }) {
  const [rounds, setRounds] = useState(8)
  const [seed, setSeed] = useState(1)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const run = async () => {
    setBusy(true); setErr('')
    try {
      const r = await api.simulate({ rounds, seed })
      onSession({ view: 'debrief', gameId: r.id })
    } catch (e) { setErr(e.message) } finally { setBusy(false) }
  }
  return (
    <div className="card">
      <p>Plays a whole game in a simulated town in a few seconds: a hider walks around, planes and buses pass, and every
        reveal is analysed by the real location engine. You then see each guess against the true path.</p>
      <label>Reveals: {rounds}<input type="range" min={2} max={16} value={rounds} onChange={(e) => setRounds(+e.target.value)} /></label>
      <label>Random seed<input type="number" value={seed} onChange={(e) => setSeed(+e.target.value)} /></label>
      {err && <p className="error">{err}</p>}
      <button className="primary" disabled={busy} onClick={run}>{busy ? 'Simulating… (~10 s)' : 'Run simulation'}</button>
    </div>
  )
}
