import { useEffect, useMemo, useRef, useState } from 'react'
import QRCode from 'qrcode'
import { api } from '../api'
import { fmtAge, useGameSocket, useGps, useNow } from '../hooks'
import { Recorder, keepAwake } from '../recorder'
import CuePanel from './CuePanel'
import GameMap from './GameMap'

export default function GameScreen({ session, onSession, onLeave }) {
  const { gameId, role } = session
  const auth = useMemo(() => (role === 'host' ? { host_token: session.hostToken } : { player_id: session.playerId, token: session.token }),
    [role, session.hostToken, session.playerId, session.token])
  const recorder = useRef(null)
  const [rec, setRec] = useState({ state: 'idle', progress: 0, msg: '' })
  const [toast, setToast] = useState('')
  const [layers, setLayers] = useState(null)
  const [catchMode, setCatchMode] = useState(false)
  const now = useNow(1000)

  const doRecord = async (m) => {
    if (!recorder.current || !recorder.current.ready) {
      setRec({ state: 'error', progress: 0, msg: 'Reveal requested but the microphone is not enabled. Tap "Enable microphone".' })
      return
    }
    setRec({ state: 'recording', progress: 0, msg: `Recording ${m.duration}s for reveal ${m.round}…` })
    try {
      const out = await recorder.current.record(m.duration, (p) => setRec((r) => ({ ...r, progress: p })))
      setRec({ state: 'uploading', progress: 1, msg: 'Uploading…' })
      await api.uploadClip(gameId, auth, out.blob, out.startTimeMs, m.round, gps.pos)
      setRec({ state: 'idle', progress: 0, msg: `Reveal ${m.round} sent (${out.durationS.toFixed(0)} s, peak level ${(out.level * 100).toFixed(0)}%).` })
    } catch (e) {
      setRec({ state: 'error', progress: 0, msg: `Recording failed: ${e.message}` })
    }
  }

  const { game, cloud, conn } = useGameSocket(gameId, auth, {
    record_now: (m) => role === 'hider' && doRecord(m),
    reveal: (m) => setToast(role === 'hider'
      ? `Reveal ${m.round.index} published: catchers now see a cloud of ±${Math.round(m.round.radius50_m || 0)} m`
      : `New reveal! The hider was within ~${Math.round(m.round.radius50_m || 0)} m of the hotspot`),
    recording: (m) => role !== 'hider' && setToast(`The hider's phone is listening (${m.reason === 'plane' ? 'a plane is coming' : 'timer'})…`),
    ended: (m) => setToast(`Game over: ${m.winner} win. ${m.reason}`),
  })
  const gps = useGps(gameId, auth, role !== 'host' && game?.status !== 'ended')

  useEffect(() => { if (toast) { const t = setTimeout(() => setToast(''), 6000); return () => clearTimeout(t) } }, [toast])
  const worldSource = game?.world?.source
  useEffect(() => {
    if (!worldSource || worldSource === 'loading') return
    api.map(gameId).then((m) => setLayers(m.layers)).catch(() => {})
  }, [gameId, worldSource])

  if (!game) return <div className="center muted">Connecting… ({conn})</div>

  const rounds = game.rounds || []
  const lastDone = [...rounds].reverse().find((r) => r.status === 'done')
  const active = [...rounds].reverse().find((r) => r.status === 'recording' || r.status === 'analysing')
  const serverOffset = cloud ? cloud.server_time * 1000 - now : 0
  const tNow = (now + serverOffset) / 1000
  const age = cloud && cloud.last_clip_mid ? tNow - cloud.last_clip_mid : null
  const lastStart = rounds.length ? rounds[rounds.length - 1].t_start : game.started_at
  const nextTimer = game.status === 'running' && lastStart ? game.reveal_interval_s - (tNow - lastStart) : null
  const isHost = role === 'host'

  const enableMic = async () => {
    try {
      recorder.current = recorder.current || new Recorder()
      await recorder.current.init()
      await keepAwake()
      setRec({ state: 'idle', progress: 0, msg: 'Microphone ready. Keep this screen open.' })
    } catch (e) {
      setRec({ state: 'error', progress: 0, msg: `Microphone blocked: ${e.message}. Phones need HTTPS (see README).` })
    }
  }
  const start = () => api.start(gameId, auth).catch((e) => setToast(e.message))
  const recordNow = () => api.recordNow(gameId, auth).catch((e) => setToast(e.message))
  const endGame = () => window.confirm('End the game for everyone?') && api.end(gameId, auth).catch((e) => setToast(e.message))
  const tryCatch = async (lat, lon) => {
    try {
      const r = await api.catch(gameId, auth, lat, lon)
      setToast(r.caught ? `Caught! ${r.distance_m} m away` : `Missed: ${r.hint}`)
    } catch (e) { setToast(e.message) }
    setCatchMode(false)
  }

  const visiblePlayers = (game.players || []).filter((p) => !(p.id === session.playerId))

  return (
    <div className="game">
      <div className="topbar">
        <div><b>{game.name}</b> · code <b className="code">{game.code}</b>{game.demo && <span className="pill">demo</span>}</div>
        <div className="muted small">{isHost ? 'host (sees everything)' : role === 'hider' ? '🕵 you are the hider' : '👮 catcher'} · {conn}</div>
        <button className="link" onClick={onLeave}>Leave</button>
      </div>

      {game.status === 'lobby' && <Lobby game={game} isHost={isHost} role={role} onStart={start} onEnableMic={enableMic} rec={rec} gps={gps} />}

      {game.status !== 'lobby' && (
        <div className="play">
          <div className="map-wrap">
            <GameMap
              center={game.center} radiusM={game.radius_m} layers={layers} cells={cloud?.cells} cellM={cloud?.cell_m}
              players={visiblePlayers} me={gps.pos} aircraft={cloud?.aircraft || []} buses={cloud?.buses || []}
              best={lastDone?.best} fitKey={game.id}
              onMapClick={catchMode ? tryCatch : undefined}
            />
            <div className="map-overlay">
              {game.status === 'running' && (
                <>
                  <div className="stat"><span>Hider last heard</span><b>{fmtAge(age)} ago</b></div>
                  <div className="stat"><span>Cloud now (50%)</span><b>{cloud ? `${cloud.radius50_m} m` : '—'}</b></div>
                  <div className="stat"><span>Next timer reveal</span><b>{active ? (active.status === 'recording' ? '🎙 listening' : '⚙ analysing') : fmtAge(nextTimer)}</b></div>
                </>
              )}
            </div>
            {toast && <div className="toast">{toast}</div>}
          </div>

          <aside className="side">
            {game.status === 'ended' && (
              <div className="card ended">
                <h3>Game over: {game.winner === 'catchers' ? 'catchers win 👮' : game.winner === 'hider' ? 'the hider escaped 🕵' : 'ended'}</h3>
                <p className="muted">{game.end_reason}</p>
                <button className="primary" onClick={() => onSession({ view: 'debrief', gameId, hostToken: session.hostToken })}>Open the debrief</button>
              </div>
            )}

            {role === 'hider' && game.status === 'running' && (
              <div className="card">
                <h4>Your microphone</h4>
                {!recorder.current?.ready && <button className="primary" onClick={enableMic}>Enable microphone</button>}
                {rec.state === 'recording' && <div className="progress"><span style={{ width: `${rec.progress * 100}%` }} /></div>}
                <p className={rec.state === 'error' ? 'error' : 'muted small'}>{rec.msg || 'Waiting for the next reveal. Keep this page open.'}</p>
                <p className="muted small">GPS: {gps.pos ? `±${Math.round(gps.pos.acc)} m (hidden from catchers)` : gps.err || 'waiting…'}</p>
                <button onClick={recordNow} disabled={!!active}>Record a reveal now (testing)</button>
              </div>
            )}

            {role === 'catcher' && game.status === 'running' && (
              <div className="card">
                <h4>Catch the hider</h4>
                <button className="primary" disabled={!gps.pos} onClick={() => tryCatch(gps.pos.lat, gps.pos.lon)}>
                  Catch at my position
                </button>
                {game.demo && (
                  <button className={catchMode ? 'on' : ''} onClick={() => setCatchMode((v) => !v)}>
                    {catchMode ? 'Tap the map where the hider is…' : 'Demo: catch by tapping the map'}
                  </button>
                )}
                <p className="muted small">You win within 40 m. GPS: {gps.pos ? `±${Math.round(gps.pos.acc)} m` : gps.err || 'waiting…'}</p>
              </div>
            )}

            {isHost && game.status === 'running' && (
              <div className="card">
                <h4>Host controls</h4>
                <div className="row">
                  <button onClick={recordNow} disabled={!!active}>Trigger a reveal now</button>
                  <button onClick={endGame}>End game</button>
                </div>
                <p className="muted small">The hider's true position is shown to you (green). Catchers never see it.</p>
              </div>
            )}

            <div className="card">
              <h4>Why the cloud is where it is</h4>
              <CuePanel round={lastDone} />
              {active && <p className="muted small">Reveal {active.index} is {active.status}…</p>}
            </div>

            <div className="card">
              <h4>Live data feeds</h4>
              <ul className="feeds small">
                <li>Map: {game.world?.source} {game.world?.features ? `(${Object.values(game.world.features).reduce((a, b) => a + b, 0)} features)` : ''}</li>
                <li>Aircraft: {game.feeds?.aircraft}</li>
                <li>Buses: {game.feeds?.buses}</li>
                <li>Speed of sound: {game.feeds?.speed_of_sound} m/s{game.feeds?.weather?.temperature_c != null ? ` (${game.feeds.weather.temperature_c} °C)` : ''}</li>
              </ul>
            </div>

            {isHost && (
              <div className="card">
                <h4>Event log</h4>
                <ul className="log small">{[...(game.events || [])].reverse().map((e, i) => (
                  <li key={i}>{new Date(e.t * 1000).toLocaleTimeString()} {e.msg}</li>))}</ul>
              </div>
            )}
          </aside>
        </div>
      )}
    </div>
  )
}

function Lobby({ game, isHost, role, onStart, onEnableMic, rec, gps }) {
  const [qr, setQr] = useState('')
  const joinUrl = `${location.origin}/?join=${game.code}`
  useEffect(() => { QRCode.toDataURL(joinUrl, { margin: 1, width: 220 }).then(setQr).catch(() => {}) }, [joinUrl])
  const hasHider = game.players.some((p) => p.role === 'hider')
  return (
    <div className="lobby">
      <div className="card">
        <h3>Waiting room</h3>
        <p>Join code <b className="code big">{game.code}</b></p>
        {qr && <img src={qr} alt="join QR code" className="qr" />}
        <p className="muted small">{joinUrl}</p>
        <h4>Players</h4>
        <ul>{game.players.map((p) => <li key={p.id}>{p.role === 'hider' ? '🕵' : '👮'} {p.name}</li>)}</ul>
        {game.demo && <p className="muted small">Demo game: the hider is simulated. Join on phones as catchers.</p>}
        <p className="muted small">Map: {game.world?.source === 'loading' ? 'loading OpenStreetMap…' : `${game.world?.source} ready`}</p>
        {isHost && (
          <button className="primary" onClick={onStart} disabled={!game.demo && !hasHider}>
            {!game.demo && !hasHider ? 'Waiting for a hider to join…' : 'Start the game'}
          </button>
        )}
      </div>
      {role === 'hider' && (
        <div className="card">
          <h3>Before you start</h3>
          <ol className="small">
            <li>Tap <b>Enable microphone</b> and allow access.</li>
            <li>Allow location (shared only with the server, to score the game).</li>
            <li>Keep this page open and the screen on during the game.</li>
          </ol>
          <button className="primary" onClick={onEnableMic}>Enable microphone</button>
          <p className={rec.state === 'error' ? 'error' : 'muted small'}>{rec.msg}</p>
          <p className="muted small">GPS: {gps.pos ? `ok (±${Math.round(gps.pos.acc)} m)` : gps.err || 'waiting…'}</p>
        </div>
      )}
    </div>
  )
}
