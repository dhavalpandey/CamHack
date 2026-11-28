import { useState } from 'react'
import Analyse from './components/Analyse'
import Debrief from './components/Debrief'
import GameScreen from './components/GameScreen'
import Home from './components/Home'

const KEY = 'echox-session'

export default function App() {
  const [session, setSessionState] = useState(() => {
    if (new URLSearchParams(location.search).get('join')) return null
    try { return JSON.parse(localStorage.getItem(KEY)) } catch { return null }
  })
  const setSession = (s) => {
    setSessionState(s)
    if (s) localStorage.setItem(KEY, JSON.stringify(s))
    else localStorage.removeItem(KEY)
    if (location.search) history.replaceState(null, '', location.pathname)
  }
  if (!session) return <Home onSession={setSession} />
  if (session.view === 'analyse') return <Analyse onLeave={() => setSession(null)} />
  if (session.view === 'debrief') return <Debrief session={session} onLeave={() => setSession(null)} />
  return <GameScreen session={session} onSession={setSession} onLeave={() => setSession(null)} />
}
