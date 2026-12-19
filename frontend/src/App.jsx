
import { useState } from 'react'
import './App.css'

function App() {
  const [algorithm, setAlgorithm] = useState('Random')
  const [selectedMove, setSelectedMove] = useState('')
  const [countdown, setCountdown] = useState(null)
  const [isPlaying, setIsPlaying] = useState(false)

  const [score, setScore] = useState({
    player: 0,
    ai: 0,
    draws: 0,
    round: 0,
  })

  const [history, setHistory] = useState([])

  const moves = ['Rock', 'Paper', 'Scissors']

  function getResult(playerMove, aiMove) {
    if (playerMove === aiMove) return 'Draw'

    if (
      (playerMove === 'Rock' && aiMove === 'Scissors') ||
      (playerMove === 'Paper' && aiMove === 'Rock') ||
      (playerMove === 'Scissors' && aiMove === 'Paper')
    ) {
      return 'Player Wins'
    }

    return 'AI Wins'
  }

  function playRound() {
    if (!selectedMove || isPlaying) return

    setIsPlaying(true)
    setCountdown(3)

    let count = 3

    const timer = setInterval(() => {
      count -= 1

      if (count > 0) {
        setCountdown(count)
      } else {
        clearInterval(timer)
        setCountdown('GO!')

        setTimeout(() => {
          const aiMove = moves[Math.floor(Math.random() * moves.length)]
          const result = getResult(selectedMove, aiMove)

          setScore((previous) => ({
            player: previous.player + (result === 'Player Wins' ? 1 : 0),
            ai: previous.ai + (result === 'AI Wins' ? 1 : 0),
            draws: previous.draws + (result === 'Draw' ? 1 : 0),
            round: previous.round + 1,
          }))

          setHistory((previous) => [
            {
              round: score.round + 1,
              player: selectedMove,
              ai: aiMove,
              result,
              algorithm,
            },
            ...previous,
          ])

          setSelectedMove('')
          setCountdown(null)
          setIsPlaying(false)
        }, 500)
      }
    }, 1000)
  }

  function resetGame() {
    setScore({ player: 0, ai: 0, draws: 0, round: 0 })
    setHistory([])
    setSelectedMove('')
    setCountdown(null)
    setIsPlaying(false)
  }

  return (
    <main className="app">
      <header className="header">
        <div>
          <h1>AI Rock Paper Scissors</h1>
          <p className="subtitle">
            Play against an AI that learns your moves!
          </p>
        </div>

        <div className="status">
          <span className="status-dot"></span>
          Game Ready
        </div>
      </header>

      <section className="scoreboard">
        <div className="score-card">
          <p>Player Wins</p>
          <h2>{score.player}</h2>
        </div>

        <div className="score-card">
          <p>AI Wins</p>
          <h2>{score.ai}</h2>
        </div>

        <div className="score-card">
          <p>Draws</p>
          <h2>{score.draws}</h2>
        </div>

        <div className="score-card">
          <p>Round</p>
          <h2>{score.round}</h2>
        </div>
      </section>

      <section className="game-card">
        <div className="game-heading">
          <div>
            <h2>Game Arena</h2>
            <p>Choose your move and challenge the AI.</p>
          </div>

          <div className="algorithm-box">
            <label htmlFor="algorithm">AI Algorithm</label>
            <select
              id="algorithm"
              value={algorithm}
              onChange={(event) => setAlgorithm(event.target.value)}
              disabled={isPlaying}
            >
              <option>Random</option>
              <option>BFS</option>
              <option>DFS</option>
              <option>A*</option>
            </select>
          </div>
        </div>

        <div className="players">
          <div className="player-box">
            <div className="player-icon">👤</div>
            <h3>Player</h3>
            <p>{selectedMove || 'Choose your move'}</p>
          </div>

          <div className="vs">VS</div>

          <div className="player-box">
            <div className="player-icon">🤖</div>
            <h3>AI Player</h3>
            <p>Waiting for round...</p>
          </div>
        </div>

        {countdown !== null && (
          <div className="countdown">{countdown}</div>
        )}

        <div className="move-area">
          <h3>Select Your Move</h3>

          <div className="move-buttons">
            {moves.map((move) => (
              <button
                key={move}
                className={`move-button ${
                  selectedMove === move ? 'selected' : ''
                }`}
                onClick={() => setSelectedMove(move)}
                disabled={isPlaying}
              >
                {move === 'Rock' && '✊'}
                {move === 'Paper' && '✋'}
                {move === 'Scissors' && '✌️'}
                <span>{move}</span>
              </button>
            ))}
          </div>

          <button
            className="play-button"
            onClick={playRound}
            disabled={!selectedMove || isPlaying}
          >
            {isPlaying ? 'Playing...' : 'Play Round'}
          </button>
        </div>
      </section>

      <section className="history-card">
        <div className="history-heading">
          <div>
            <h2>Recent Game History</h2>
            <p>Check your previous rounds.</p>
          </div>

          <button className="reset-button" onClick={resetGame}>
            Reset Game
          </button>
        </div>

        {history.length === 0 ? (
          <p className="empty-history">No games played yet. Start your first round!</p>
        ) : (
          <div className="table-wrapper">
            <table>
              <thead>
                <tr>
                  <th>Round</th>
                  <th>Player</th>
                  <th>AI</th>
                  <th>Algorithm</th>
                  <th>Result</th>
                </tr>
              </thead>

              <tbody>
                {history.map((game) => (
                  <tr key={game.round}>
                    <td>{game.round}</td>
                    <td>{game.player}</td>
                    <td>{game.ai}</td>
                    <td>{game.algorithm}</td>
                    <td>{game.result}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <footer>
        AI Rock Paper Scissors Project | React + Vite
      </footer>
    </main>
  )
}

export default App
