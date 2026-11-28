import { useEffect, useRef, useState } from 'react'
import { api, connectSocket } from './api'

// Live game state + cloud via WebSocket.
export function useGameSocket(gameId, auth, handlers = {}) {
  const [game, setGame] = useState(null)
  const [cloud, setCloud] = useState(null)
  const [conn, setConn] = useState('connecting')
  const h = useRef(handlers)
  h.current = handlers
  const key = JSON.stringify(auth)
  useEffect(() => {
    if (!gameId) return
    const stop = connectSocket(gameId, auth, (m) => {
      if (m.type === 'state') setGame(m.game)
      else if (m.type === 'cloud') setCloud(m)
      if (h.current[m.type]) h.current[m.type](m)
    }, setConn)
    return stop
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [gameId, key])
  return { game, cloud, conn }
}

// Watches GPS and reports to the server every few seconds.
export function useGps(gameId, auth, enabled = true) {
  const [pos, setPos] = useState(null)
  const [err, setErr] = useState(null)
  const last = useRef(0)
  const key = JSON.stringify(auth)
  useEffect(() => {
    if (!enabled || !gameId || !navigator.geolocation) {
      if (enabled && !navigator.geolocation) setErr('GPS not available in this browser')
      return
    }
    const id = navigator.geolocation.watchPosition(
      (p) => {
        const v = { lat: p.coords.latitude, lon: p.coords.longitude, acc: p.coords.accuracy }
        setPos(v)
        setErr(null)
        const now = Date.now()
        if (now - last.current > 4000) {
          last.current = now
          api.position(gameId, auth, v.lat, v.lon, v.acc).catch(() => {})
        }
      },
      (e) => setErr(e.message || 'GPS permission denied'),
      { enableHighAccuracy: true, maximumAge: 2000, timeout: 20000 },
    )
    return () => navigator.geolocation.clearWatch(id)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [gameId, key, enabled])
  return { pos, err }
}

export function useNow(ms = 1000) {
  const [now, setNow] = useState(Date.now())
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), ms)
    return () => clearInterval(t)
  }, [ms])
  return now
}

export function fmtAge(seconds) {
  if (seconds == null || !isFinite(seconds)) return '—'
  const s = Math.max(0, Math.round(seconds))
  const m = Math.floor(s / 60)
  return m ? `${m}m ${String(s % 60).padStart(2, '0')}s` : `${s}s`
}
