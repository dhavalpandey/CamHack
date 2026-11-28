import { useEffect } from 'react'
import {
  Circle, CircleMarker, MapContainer, Polyline, Rectangle, TileLayer, Tooltip, useMap, useMapEvents,
} from 'react-leaflet'
import 'leaflet/dist/leaflet.css'

const LAYER_STYLE = {
  water: { color: '#3aa0ff', weight: 3, opacity: 0.8 },
  major_road: { color: '#9aa3b5', weight: 3, opacity: 0.55 },
  railway: { color: '#c9c9c9', weight: 2, dashArray: '6 5', opacity: 0.8 },
  green_edge: { color: '#38c172', weight: 1, opacity: 0.6 },
}
const POINT_STYLE = {
  signal_crossing: { color: '#ffd23f', r: 4, label: 'Signal crossing' },
  church: { color: '#c58cff', r: 5, label: 'Church / bells' },
  weir: { color: '#3aa0ff', r: 5, label: 'Weir' },
  fountain: { color: '#3aa0ff', r: 4, label: 'Fountain' },
  level_crossing: { color: '#ff6b6b', r: 4, label: 'Level crossing' },
  substation: { color: '#ff9f43', r: 4, label: 'Substation' },
}

function ClickCatcher({ onClick }) {
  useMapEvents({ click: (e) => onClick && onClick(e.latlng.lat, e.latlng.lng) })
  return null
}

function Recenter({ center, radiusM, fitKey }) {
  const map = useMap()
  useEffect(() => {
    if (!center) return
    const dLat = (radiusM / 111320) * 1.15
    const dLon = dLat / Math.cos((center[0] * Math.PI) / 180)
    try {
      map.fitBounds([[center[0] - dLat, center[1] - dLon], [center[0] + dLat, center[1] + dLon]], { animate: false })
    } catch { /* map not ready yet */ }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [fitKey])
  return null
}

export default function GameMap({
  center, radiusM, layers, cells, cellM, players = [], me, aircraft = [], buses = [],
  truePath, estimates = [], best, hotspots = [], onMapClick, fitKey = 'x', height = '100%', showLayers = true,
}) {
  const half = (cellM || 30) / 2
  return (
    <MapContainer center={center} zoom={15} preferCanvas zoomAnimation={false} fadeAnimation={false} style={{ height, width: '100%' }} zoomControl={false}>
      <TileLayer
        url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
        attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
        maxZoom={19}
      />
      <Recenter center={center} radiusM={radiusM} fitKey={fitKey} />
      <ClickCatcher onClick={onMapClick} />
      <Circle center={center} radius={radiusM} pathOptions={{ color: '#ffb020', weight: 2, fill: false, dashArray: '8 6' }} />

      {showLayers && layers && Object.entries(layers.lines || {}).map(([k, lines]) =>
        lines.map((ln, i) => <Polyline key={`${k}${i}`} positions={ln} pathOptions={LAYER_STYLE[k] || { color: '#888', weight: 1 }} />))}
      {showLayers && layers && Object.entries(layers.points || {}).filter(([k]) => POINT_STYLE[k]).map(([k, pts]) =>
        pts.map((p, i) => (
          <CircleMarker key={`${k}${i}`} center={p} radius={POINT_STYLE[k].r}
            pathOptions={{ color: POINT_STYLE[k].color, fillOpacity: 0.9, weight: 1 }}>
            <Tooltip>{POINT_STYLE[k].label}</Tooltip>
          </CircleMarker>
        )))}

      {cells && cells.map(([lat, lon, w], i) => {
        const dLat = half / 111320
        const dLon = dLat / Math.cos((lat * Math.PI) / 180)
        return (
          <Rectangle key={i} bounds={[[lat - dLat, lon - dLon], [lat + dLat, lon + dLon]]}
            pathOptions={{ stroke: false, fillColor: '#ff5a36', fillOpacity: 0.08 + 0.55 * w }} />
        )
      })}
      {best && (
        <CircleMarker center={best} radius={7} pathOptions={{ color: '#fff', fillColor: '#ff5a36', fillOpacity: 1, weight: 2 }}>
          <Tooltip permanent direction="top" offset={[0, -6]}>best guess</Tooltip>
        </CircleMarker>
      )}

      {hotspots.map((h, i) => (
        <CircleMarker key={`hs${i}`} center={[h.lat, h.lon]} radius={i === 0 ? 8 : 6}
          pathOptions={{ color: '#fff', weight: 2, fillColor: '#ff5a36', fillOpacity: 0.95 }}>
          <Tooltip permanent direction="top" offset={[0, -6]}>#{i + 1} · {Math.round(h.share * 100)}%</Tooltip>
        </CircleMarker>
      ))}
      {truePath && truePath.length > 1 && (
        <Polyline positions={truePath.map((p) => [p[0], p[1]])} pathOptions={{ color: '#7CFFB2', weight: 3, opacity: 0.9 }} />
      )}
      {estimates.map((e, i) => (
        <span key={`e${i}`}>
          {e.truth && <Polyline positions={[e.best, e.truth]} pathOptions={{ color: '#ff5a36', weight: 2, dashArray: '4 4' }} />}
          <CircleMarker center={e.best} radius={9} pathOptions={{ color: '#fff', fillColor: '#ff5a36', fillOpacity: 1, weight: 2 }}>
            <Tooltip permanent direction="center" className="num-tip">{e.index}</Tooltip>
          </CircleMarker>
          {e.truth && <CircleMarker center={e.truth} radius={5} pathOptions={{ color: '#7CFFB2', fillOpacity: 1 }} />}
        </span>
      ))}

      {aircraft.map((a) => (
        <CircleMarker key={a.id} center={[a.lat, a.lon]} radius={6} pathOptions={{ color: '#9be7ff', fillColor: '#9be7ff', fillOpacity: 0.9 }}>
          <Tooltip direction="right">✈ {a.label} · {Math.round(a.alt)} m</Tooltip>
        </CircleMarker>
      ))}
      {buses.map((b) => (
        <CircleMarker key={b.id} center={[b.lat, b.lon]} radius={6} pathOptions={{ color: '#fff', weight: 1.5, fillColor: '#ff8c1a', fillOpacity: 0.95 }}>
          <Tooltip direction="right">🚌 {b.label}</Tooltip>
        </CircleMarker>
      ))}
      {players.filter((p) => p.pos).map((p) => (
        <CircleMarker key={p.id} center={p.pos} radius={7}
          pathOptions={{ color: '#fff', weight: 2, fillOpacity: 1, fillColor: p.role === 'hider' ? '#7CFFB2' : '#3aa0ff' }}>
          <Tooltip direction="top">{p.role === 'hider' ? '🕵 ' : '👮 '}{p.name}</Tooltip>
        </CircleMarker>
      ))}
      {me && (
        <CircleMarker center={[me.lat, me.lon]} radius={8} pathOptions={{ color: '#fff', weight: 3, fillColor: '#3aa0ff', fillOpacity: 1 }}>
          <Tooltip direction="bottom">you</Tooltip>
        </CircleMarker>
      )}
    </MapContainer>
  )
}
