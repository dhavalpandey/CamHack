# Echo X: Scotland Yard by sound

CamHack 2026 · theme **Out of Sync**

One player (the hider, Mr X) walks around town. Every few minutes their phone records background sound,
and **only sound**. The server works out roughly where it was recorded by matching what it hears against
live public data: planes overhead, buses, church bells, crossing beeps, running water, road noise and more.
The catchers see a cloud on the map, but it is always **out of sync**: it shows where the hider *was*,
and it grows every second until the next reveal.

## Quick start (macOS)

Needs Python 3.9+ and Node 18+ (`brew install python@3.12 node`).

```bash
cd ~/Documents/echo-x
./start.sh            # backend :8000 + frontend https://localhost:5173 (phones can join)
./start.sh laptop     # single server on http://localhost:8000, laptop only
./start.sh test       # run the backend tests
```

Then open the app and try, in order:

1. **Instant simulation.** A whole game in a simulated town in ~10 seconds, with each guess drawn against the true path.
2. **Create a game → Demo mode.** A real-time game with a simulated hider, planes and buses. Join from phones
   as catchers (scan the QR code); catch by tapping the map.
3. **Analyse a recording.** Upload any audio (wav, m4a from Voice Memos, mp3…) or record 30 s, pick the search area,
   and get the most likely spots with their probabilities and the cues behind them.
4. **Create a game (demo off).** The real thing. One phone joins as hider, others as catchers, and you go outside.

Phones must use the `https://<laptop-ip>:5173` address (microphone and GPS need HTTPS) and be on the same Wi-Fi.
Accept the self-signed certificate warning once.

## How the location is worked out

```
hider phone ──15–60 s WAV──▶ detectors ──▶ cues (likelihood maps) ──▶ grid Bayes filter ──▶ catchers' map
                                ▲                   ▲                       ▲
                       numpy/scipy DSP    live feeds + OpenStreetMap   walking-speed spread
```

| Tier | Cue | Heard as | Checked against |
| --- | --- | --- | --- |
| A | Plane | engine tone whose pitch falls (Doppler) | OpenSky live aircraft positions; physics simulation of what every map cell would hear |
| A | Bus | short loud low-frequency pass | Bus Open Data Service live bus positions (England, needs key) |
| A | Plane expected but not heard | silence while a low plane passed | rules out cells under its path |
| B | Crossing beeps | pulsed 1.5–4 kHz tone | OpenStreetMap signal crossings |
| B | Bells | ringing onsets | OpenStreetMap places of worship |
| B | Water | steady broadband hiss | rivers, weirs, fountains |
| B | Birds | gliding chirps | parks, green space, water |
| B | Rail | long low rumble | railway lines |
| B | Voices | 2.5–6.5 Hz syllable rhythm | shops, pubs, markets |
| B | Road noise level | low-band level | distance to major roads |
| B | Echo | decay time after transients | building density |
| B | Transformer buzz | 100 Hz hum | substations |
| B | Spoken place names | optional `faster-whisper` | OpenStreetMap names |
| C | Grid hum | 50 Hz frequency drift | Elexon GB system frequency (live check, not location) |
| C | Weather | wind / rain | Open-Meteo; temperature also sets the speed of sound |

Reveals are triggered by a timer **or automatically when a low plane is predicted to pass**, so most clips contain a plane.

The plane cue is the most precise. For each aircraft track and each map cell, the server solves when the sound
heard at each moment left the plane (sound travels ~340 m/s, so it is several seconds late, which is the
"out of sync" physics), predicts the Doppler pitch curve, and compares it with the measured one. The
curve's timing gives when the plane was closest, and its steepness gives how far away the listener was.

### Measured on the simulator

`python backend/scripts/run_demo.py --rounds 8 --seed 1` (simulated town, 1 km radius):

- plane-triggered reveals: typically **30–120 m** error
- reveals with no plane: **100–600 m**, depending on what else is audible

Real streets are noisier than the simulator. Use the debrief screen after a real game to measure true accuracy.

## Project layout

```
backend/
  app/main.py            FastAPI routes + WebSocket
  app/game.py            games, rounds, feed polling, demo loop, instant simulation
  app/audio/detectors.py signal-processing detectors (aircraft, crossings, bells, water, …)
  app/cues.py            detections + public data → likelihood maps
  app/fusion.py          grid Bayes filter (spread at walking speed, sharpen on evidence)
  app/feeds/             OpenSky, Bus Open Data, Overpass (OSM), Open-Meteo, Elexon
  app/sim/synth.py       demo town, traffic, hider, and physically simulated audio
  tests/                 pytest suite (detectors, plane localisation, full API flow)
frontend/
  src/components/        Home, GameScreen (host/hider/catcher), Debrief, Analyse, GameMap, CuePanel
  src/recorder.js        raw mic capture (processing off) → 16 kHz WAV
```

## Audio formats and reliability

- The browser converts uploads to 16 kHz WAV before sending; the server also has a tolerant WAV parser
  (8/16/24/32-bit, float, extensible, extra chunks) and uses `ffmpeg` for anything else if installed (`brew install ffmpeg`).
- OpenStreetMap is fetched from several Overpass mirrors with retries and a time cap, then cached in `backend/data/osm_cache`
  for a week, so the first analysis of an area takes 10–40 s and repeats are instant. If every mirror fails, the analysis
  still runs with sound-only and plane cues.
- Results list several **hotspots** with their share of probability: a clip next to *a* crossing honestly means
  "near one of these crossings" until another cue (plane, water, bells…) picks between them.

## Optional keys

Copy `backend/.env.example` to `backend/.env`. With no keys: planes work anonymously (polled every
90 s), buses are skipped. Set `ECHOX_OFFLINE=1` to run with no internet (demo mode only).

## Known limits

- Browsers stop recording if the hider locks the phone or leaves the page; the app requests a screen wake lock.
- Phone microphones are uncalibrated, so loudness-based cues are deliberately weak.
- Live buses, roadworks and noise maps are England-specific; planes, maps, weather work anywhere.
- Game state is in memory (restart = new games); clips and results are saved in `backend/data/`.
