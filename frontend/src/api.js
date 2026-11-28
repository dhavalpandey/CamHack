// Thin client for the Echo X FastAPI backend.

async function req(method, path, body) {
  const opt = { method, headers: {} }
  if (body instanceof FormData) opt.body = body
  else if (body !== undefined) {
    opt.headers['Content-Type'] = 'application/json'
    opt.body = JSON.stringify(body)
  }
  const r = await fetch(path, opt)
  const text = await r.text()
  let data
  try { data = text ? JSON.parse(text) : {} } catch { data = { detail: text } }
  if (!r.ok) throw new Error(typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail || data))
  return data
}

export const api = {
  health: () => req('GET', '/api/health'),
  createGame: (body) => req('POST', '/api/games', body),
  byCode: (code) => req('GET', `/api/games/by-code/${encodeURIComponent(code)}`),
  join: (id, name, role) => req('POST', `/api/games/${id}/join`, { name, role }),
  start: (id, auth) => req('POST', `/api/games/${id}/start`, auth),
  state: (id, auth) => req('GET', `/api/games/${id}/state?${new URLSearchParams(clean(auth))}`),
  map: (id) => req('GET', `/api/games/${id}/map`),
  position: (id, auth, lat, lon, acc) => req('POST', `/api/games/${id}/position`, { ...auth, lat, lon, acc }),
  recordNow: (id, auth) => req('POST', `/api/games/${id}/record-now`, auth),
  catch: (id, auth, lat, lon) => req('POST', `/api/games/${id}/catch`, { ...auth, lat, lon }),
  end: (id, auth) => req('POST', `/api/games/${id}/end`, auth),
  debrief: (id, hostToken) => req('GET', `/api/games/${id}/debrief${hostToken ? `?host_token=${hostToken}` : ''}`),
  simulate: (body) => req('POST', '/api/simulate', body),
  uploadClip: (id, auth, blob, startTimeMs, roundIndex, pos) => {
    const fd = new FormData()
    fd.append('player_id', auth.player_id)
    fd.append('token', auth.token)
    fd.append('start_time_ms', String(startTimeMs))
    if (roundIndex) fd.append('round_index', String(roundIndex))
    if (pos) { fd.append('lat', String(pos.lat)); fd.append('lon', String(pos.lon)) }
    fd.append('file', blob, 'clip.wav')
    return req('POST', `/api/games/${id}/clips`, fd)
  },
  analyse: (file, lat, lon, radiusM, demoMap, startTimeMs) => {
    const fd = new FormData()
    fd.append('file', file)
    fd.append('lat', String(lat))
    fd.append('lon', String(lon))
    fd.append('radius_m', String(radiusM))
    fd.append('demo_map', demoMap ? 'true' : 'false')
    if (startTimeMs) fd.append('start_time_ms', String(startTimeMs))
    return req('POST', '/api/analyse', fd)
  },
}

function clean(o) {
  const out = {}
  for (const [k, v] of Object.entries(o || {})) if (v !== undefined && v !== null) out[k] = v
  return out
}

// Auto-reconnecting WebSocket. onMessage receives parsed JSON.
export function connectSocket(gameId, auth, onMessage, onStatus) {
  let ws = null
  let closed = false
  let retry = 0
  let pingTimer = null
  const open = () => {
    const proto = location.protocol === 'https:' ? 'wss' : 'ws'
    const qs = new URLSearchParams(clean(auth))
    ws = new WebSocket(`${proto}://${location.host}/ws/${gameId}?${qs}`)
    ws.onopen = () => {
      retry = 0
      onStatus && onStatus('connected')
      pingTimer = setInterval(() => ws.readyState === 1 && ws.send('ping'), 20000)
    }
    ws.onmessage = (ev) => {
      try { onMessage(JSON.parse(ev.data)) } catch (e) { console.error(e) }
    }
    ws.onclose = () => {
      clearInterval(pingTimer)
      onStatus && onStatus('disconnected')
      if (!closed) setTimeout(open, Math.min(10000, 500 * 2 ** retry++))
    }
  }
  open()
  return () => { closed = true; clearInterval(pingTimer); ws && ws.close() }
}
