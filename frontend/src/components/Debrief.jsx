import { useEffect, useState } from 'react'
import { api } from '../api'
import CuePanel from './CuePanel'
import GameMap from './GameMap'

export default function Debrief({ session, onLeave }) {
  const [d, setD] = useState(null)
  const [err, setErr] = useState('')
  const [sel, setSel] = useState(null)
  useEffect(() => {
    api.debrief(session.gameId, session.hostToken).then(setD).catch((e) => setErr(e.message))
  }, [session.gameId, session.hostToken])
  if (err) return <div className="center"><p className="error">{err}</p><button onClick={onLeave}>Back</button></div>
  if (!d) return <div className="center muted">Loading debrief…</div>
  const g = d.game
  const rounds = g.rounds.filter((r) => r.status === 'done')
  const estimates = rounds.map((r) => ({ index: r.index, best: r.best, truth: r.truth }))
  const selected = rounds.find((r) => r.index === sel) || rounds[rounds.length - 1]
  const maxErr = Math.max(100, ...rounds.map((r) => r.error_m || 0))
  return (
    <div className="game">
      <div className="topbar">
        <div><b>Debrief: {g.name}</b>{g.demo && <span className="pill">demo</span>}</div>
        <div className="muted small">{g.end_reason || g.status}</div>
        <button className="link" onClick={onLeave}>Home</button>
      </div>
      <div className="play">
        <div className="map-wrap">
          <GameMap center={g.center} radiusM={g.radius_m} layers={d.layers} truePath={d.true_path} estimates={estimates} fitKey={g.id} />
          <div className="map-overlay legend small">
            <div><span className="sw" style={{ background: '#7CFFB2' }} /> hider's true path</div>
            <div><span className="sw" style={{ background: '#ff5a36' }} /> numbered best guesses, dashed to the truth</div>
          </div>
        </div>
        <aside className="side">
          <div className="card">
            <h4>How close did the sound get?</h4>
            <p>{rounds.length} reveals · median error <b>{d.stats.median_error_m != null ? `${Math.round(d.stats.median_error_m)} m` : '—'}</b> ·
              best <b>{d.stats.best_error_m != null ? `${Math.round(d.stats.best_error_m)} m` : '—'}</b></p>
            <div className="bars">
              {rounds.map((r) => (
                <button key={r.index} className={`barrow ${selected && selected.index === r.index ? 'on' : ''}`} onClick={() => setSel(r.index)}>
                  <span className="lbl">#{r.index} {r.reason === 'plane' ? '✈' : r.reason === 'manual' ? '✋' : '⏱'}</span>
                  <span className="track"><span style={{ width: `${((r.error_m || 0) / maxErr) * 100}%` }} /></span>
                  <span className="val">{r.error_m != null ? `${Math.round(r.error_m)} m` : '—'}</span>
                </button>
              ))}
            </div>
            <p className="muted small">✈ plane-triggered · ⏱ timer · ✋ manual. Error = distance from the best guess to the hider's real position.</p>
          </div>
          {selected && (
            <div className="card">
              <CuePanel round={selected} />
              {g.name !== 'Instant simulation' && (
                <audio controls preload="none" src={`/api/games/${g.id}/clips/${selected.index}${session.hostToken ? `?host_token=${session.hostToken}` : ''}`} />
              )}
            </div>
          )}
        </aside>
      </div>
    </div>
  )
}
