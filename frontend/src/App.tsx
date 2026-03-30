import { CameraFeed } from './components/CameraFeed';
import { Dashboard } from './components/Dashboard';
import { useWebSocket } from './hooks/useWebSocket';

function App() {
  const { isConnected, latestResult, sendFrame, history, isRecording, startRecording, stopRecording, framePending } = useWebSocket();

  return (
    <div className="app-container">
      <header className="app-header">
        <h1>Facial Palsy for Genetic Diabetes</h1>
        <div className={`status-badge ${isConnected ? 'connected' : 'disconnected'}`}>
          <span className="dot"></span>
          {isConnected ? 'System Online' : 'Connecting to Core...'}
        </div>
      </header>

      <main className="main-content">
        <section className="camera-section">
          <div className="card glass">
            <CameraFeed onFrameExtracted={sendFrame} latestResult={latestResult} framePending={framePending} />
          </div>
        </section>

        <section className="dashboard-section">
           <div className="card glass dashboard-glass">
            <Dashboard 
                latestResult={latestResult} 
                history={history} 
                isRecording={isRecording}
                onStartRecording={startRecording}
                onStopRecording={stopRecording}
            />
           </div>
        </section>
      </main>
    </div>
  );
}

export default App;
