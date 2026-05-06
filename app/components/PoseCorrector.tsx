'use client';

import { useState, useRef, useEffect } from 'react';

// this is subject to change
const EXERCISES = [
  {
    id: 1,
    name: 'Shoulder Flexion',
    description: 'Raise arms forward to shoulder height',
    targetJoints: ['leftShoulder', 'rightShoulder', 'leftElbow', 'rightElbow', 'leftWrist', 'rightWrist'],
  },
  {
    id: 2,
    name: 'Hip Abduction',
    description: 'Move leg outward from midline while standing',
    targetJoints: ['leftHip', 'rightHip', 'leftKnee', 'rightKnee'],
  },
  {
    id: 3,
    name: 'Knee Extension',
    description: 'Straighten knee from seated position',
    targetJoints: ['leftKnee', 'rightKnee', 'leftAnkle', 'rightAnkle', 'leftHip', 'rightHip'],
  },
  {
    id: 4,
    name: 'Ankle Dorsiflexion',
    description: 'Pull toes toward shin, flex foot upward',
    targetJoints: ['leftAnkle', 'rightAnkle', 'leftKnee', 'rightKnee'],
  },
  {
    id: 5,
    name: 'Lumbar Extension',
    description: 'Arch lower back, extend spine from flexed position',
    targetJoints: ['leftHip', 'rightHip', 'leftShoulder', 'rightShoulder'],
  },
  {
    id: 6,
    name: 'Cervical Rotation',
    description: 'Rotate head left and right through full range',
    targetJoints: ['nose', 'leftShoulder', 'rightShoulder'],
  },
];

// Joint positions as [x%, y%] within a 16:9 video frame (standing figure, front view)
const JOINT_POSITIONS: Record<string, [number, number]> = {
  nose:           [50,   10],
  leftShoulder:   [40,   26],
  rightShoulder:  [60,   26],
  leftElbow:      [33,   38],
  rightElbow:     [67,   38],
  leftWrist:      [28,   52],
  rightWrist:     [72,   52],
  leftHip:        [43,   55],
  rightHip:       [57,   55],
  leftKnee:       [42,   72],
  rightKnee:      [58,   72],
  leftAnkle:      [41,   88],
  rightAnkle:     [59,   88],
};

const CONNECTIONS: [string, string][] = [
  ['nose',          'leftShoulder'],
  ['nose',          'rightShoulder'],
  ['leftShoulder',  'rightShoulder'],
  ['leftShoulder',  'leftElbow'],
  ['leftElbow',     'leftWrist'],
  ['rightShoulder', 'rightElbow'],
  ['rightElbow',    'rightWrist'],
  ['leftShoulder',  'leftHip'],
  ['rightShoulder', 'rightHip'],
  ['leftHip',       'rightHip'],
  ['leftHip',       'leftKnee'],
  ['leftKnee',      'leftAnkle'],
  ['rightHip',      'rightKnee'],
  ['rightKnee',     'rightAnkle'],
];

type JointConfidence = Record<string, number>;

function confidenceColor(conf: number): string {
  if (conf >= 0.75) return '#00ff88';
  if (conf >= 0.5)  return '#ffd600';
  return '#ff4444';
}

function initConfidence(): JointConfidence {
  return Object.fromEntries(
    Object.keys(JOINT_POSITIONS).map(k => [k, 0.4 + Math.random() * 0.5])
  );
}

function formatJointName(joint: string): string {
  return joint.replace(/([A-Z])/g, ' $1').trim();
}

export default function PoseCorrector() {
  const [exerciseId, setExerciseId]         = useState(1);
  const [targetReps, setTargetReps]         = useState(10);
  const [completedReps, setCompletedReps]   = useState(0);
  const [isRunning, setIsRunning]           = useState(false);
  const [repLog, setRepLog]                 = useState<boolean[]>([]);
  const [confidence, setConfidence]         = useState<JointConfidence>(initConfidence);
  const [poseScore, setPoseScore]           = useState<number | null>(null);

  const videoRef   = useRef<HTMLVideoElement>(null);
  const streamRef  = useRef<MediaStream | null>(null);

  const exercise = EXERCISES.find(e => e.id === exerciseId)!;

  // Simulate live confidence jitter when running
  useEffect(() => {
    if (!isRunning) return;
    const id = setInterval(() => {
      setConfidence(prev => {
        const next = { ...prev };
        for (const key of Object.keys(next)) {
          next[key] = Math.min(1, Math.max(0.2, next[key] + (Math.random() - 0.5) * 0.12));
        }
        return next;
      });
    }, 600);
    return () => clearInterval(id);
  }, [isRunning]);

  // Simulate incoming reps
  useEffect(() => {
    if (!isRunning || completedReps >= targetReps) return;
    const delay = 3000 + Math.random() * 2000;
    const id = setTimeout(() => {
      const correct = Math.random() > 0.3;
      setRepLog(prev => [...prev, correct]);
      setCompletedReps(prev => prev + 1);
      setPoseScore(correct ? 0.72 + Math.random() * 0.28 : 0.25 + Math.random() * 0.35);
    }, delay);
    return () => clearTimeout(id);
  }, [isRunning, completedReps, targetReps]);

  // Auto-stop when done
  useEffect(() => {
    if (isRunning && completedReps >= targetReps) setIsRunning(false);
  }, [completedReps, targetReps, isRunning]);

  async function startWebcam() {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true });
      streamRef.current = stream;
      if (videoRef.current) videoRef.current.srcObject = stream;
    } catch {
      // No webcam — placeholder mode continues
    }
  }

  function stopWebcam() {
    streamRef.current?.getTracks().forEach(t => t.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
  }

  function handleStartStop() {
    if (isRunning) {
      setIsRunning(false);
      stopWebcam();
    } else {
      setCompletedReps(0);
      setRepLog([]);
      setPoseScore(null);
      setConfidence(initConfidence());
      setIsRunning(true);
      startWebcam();
    }
  }

  function selectExercise(id: number) {
    setExerciseId(id);
    setIsRunning(false);
    stopWebcam();
    setCompletedReps(0);
    setRepLog([]);
    setPoseScore(null);
    setConfidence(initConfidence());
  }

  const correctCount = repLog.filter(Boolean).length;
  const accuracy     = repLog.length > 0 ? (correctCount / repLog.length) * 100 : null;
  const lastRep      = repLog.length > 0 ? repLog[repLog.length - 1] : undefined;

  const targetConfs    = exercise.targetJoints.map(j => confidence[j] ?? 0);
  const avgTargetConf  = targetConfs.length > 0
    ? targetConfs.reduce((a, b) => a + b, 0) / targetConfs.length
    : 0;

  return (
    <div
      className="flex h-screen overflow-hidden font-sans"
      style={{ background: '#0a0a0f', color: '#e0e0ff' }}
    >
      {/* ── Left Sidebar ─────────────────────────────────────────── */}
      <aside
        className="flex-shrink-0 flex flex-col gap-6 p-5 overflow-y-auto"
        style={{ width: 272, background: '#10101a', borderRight: '1px solid #1e1e2e' }}
      >
        <h1 className="text-base font-bold tracking-wide" style={{ color: '#00f5d4' }}>
          PT Pose Corrector
        </h1>

        {/* Exercise selector */}
        <section>
          <p className="text-xs font-semibold uppercase tracking-wider mb-2" style={{ color: '#606080' }}>
            Exercise
          </p>
          <div className="flex flex-col gap-1.5">
            {EXERCISES.map(ex => {
              const active = exerciseId === ex.id;
              return (
                <button
                  key={ex.id}
                  onClick={() => selectExercise(ex.id)}
                  className="flex items-center gap-3 rounded-lg px-3 py-2 text-left text-sm transition-colors"
                  style={{
                    background:   active ? 'rgba(0,245,212,0.08)' : 'transparent',
                    border:       `1px solid ${active ? '#00f5d4' : '#252535'}`,
                    color:        active ? '#00f5d4' : '#9090b0',
                  }}
                >
                  <span
                    className="flex-shrink-0 w-6 h-6 rounded-full flex items-center justify-center text-xs font-bold"
                    style={{ background: '#1a1a2a', color: active ? '#00f5d4' : '#606080' }}
                  >
                    {ex.id}
                  </span>
                  {ex.name}
                </button>
              );
            })}
          </div>
        </section>

        {/* Rep target */}
        <section>
          <p className="text-xs font-semibold uppercase tracking-wider mb-2" style={{ color: '#606080' }}>
            Target Reps
          </p>
          <div className="flex items-center gap-3">
            <button
              onClick={() => setTargetReps(r => Math.max(1, r - 1))}
              className="w-8 h-8 rounded-lg flex items-center justify-center text-lg transition-colors"
              style={{ background: '#1a1a2a', border: '1px solid #252535', color: '#909090' }}
            >
              −
            </button>
            <span className="flex-1 text-center text-3xl font-bold" style={{ color: '#ffffff' }}>
              {targetReps}
            </span>
            <button
              onClick={() => setTargetReps(r => r + 1)}
              className="w-8 h-8 rounded-lg flex items-center justify-center text-lg transition-colors"
              style={{ background: '#1a1a2a', border: '1px solid #252535', color: '#909090' }}
            >
              +
            </button>
          </div>
        </section>

        {/* Start / Stop */}
        <button
          onClick={handleStartStop}
          className="w-full py-3 rounded-xl font-bold text-sm tracking-wide transition-all"
          style={{
            background:  isRunning ? 'rgba(255,68,68,0.12)' : 'rgba(0,245,212,0.12)',
            border:      `1px solid ${isRunning ? '#ff4444' : '#00f5d4'}`,
            color:       isRunning ? '#ff4444' : '#00f5d4',
          }}
        >
          {isRunning ? 'Stop Session' : 'Start Session'}
        </button>

        {/* Exercise description */}
        <p className="mt-auto text-xs leading-relaxed" style={{ color: '#606080' }}>
          <span style={{ color: '#909090', fontWeight: 600 }}>{exercise.name}: </span>
          {exercise.description}
        </p>
      </aside>

      {/* ── Main Viewport ─────────────────────────────────────────── */}
      <main className="flex-1 flex flex-col items-center justify-center gap-4 p-6 min-w-0">
        {/* Video + skeleton overlay */}
        <div className="relative w-full" style={{ aspectRatio: '16/9', maxHeight: 'calc(100vh - 160px)' }}>
          {/* Dark canvas */}
          <div
            className="absolute inset-0 rounded-2xl overflow-hidden"
            style={{ background: '#05050a', border: '1px solid #1e1e2e' }}
          >
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              className="w-full h-full object-cover"
              style={{ opacity: 0.85, transform: 'scaleX(-1)' }}
            />
            {!isRunning && (
              <div className="absolute inset-0 flex items-center justify-center">
                <p className="text-sm" style={{ color: '#2a2a3a' }}>
                  Start a session to activate camera
                </p>
              </div>
            )}
          </div>

          {/* SVG skeleton / heatmap overlay */}
          <svg
            className="absolute inset-0 w-full h-full pointer-events-none"
            viewBox="0 0 100 56.25"
            preserveAspectRatio="none"
          >
            {/* Bone connections */}
            {CONNECTIONS.map(([a, b]) => {
              const [ax, ay] = JOINT_POSITIONS[a];
              const [bx, by] = JOINT_POSITIONS[b];
              const avg      = ((confidence[a] ?? 0) + (confidence[b] ?? 0)) / 2;
              return (
                <line
                  key={`${a}-${b}`}
                  x1={ax} y1={ay * 0.5625}
                  x2={bx} y2={by * 0.5625}
                  stroke={confidenceColor(avg)}
                  strokeWidth="0.35"
                  strokeOpacity={isRunning ? 0.55 : 0.15}
                />
              );
            })}

            {/* Joint dots with heatmap coloring */}
            {Object.entries(JOINT_POSITIONS).map(([name, [x, y]]) => {
              const conf     = confidence[name] ?? 0;
              const isTarget = exercise.targetJoints.includes(name);
              const color    = confidenceColor(conf);
              const r        = isTarget ? 1.3 : 0.75;
              const opacity  = isRunning ? (isTarget ? 1 : 0.45) : 0.18;
              return (
                <g key={name}>
                  {isTarget && isRunning && (
                    <circle cx={x} cy={y * 0.5625} r={r + 1.8} fill={color} opacity={0.12} />
                  )}
                  <circle cx={x} cy={y * 0.5625} r={r} fill={color} opacity={opacity} />
                </g>
              );
            })}
          </svg>

          {/* Corner badge: exercise name */}
          <div
            className="absolute top-3 left-3 px-3 py-1 rounded-lg text-xs font-semibold"
            style={{ background: 'rgba(10,10,20,0.75)', border: '1px solid #2a2a3a', color: '#00f5d4' }}
          >
            {exercise.name}
          </div>
        </div>

        {/* Status bar */}
        <div className="flex items-center gap-6 text-xs" style={{ color: '#606080' }}>
          <span className="flex items-center gap-2" style={{ color: isRunning ? '#00ff88' : '#3a3a4a' }}>
            <span
              className="w-1.5 h-1.5 rounded-full"
              style={{
                background: isRunning ? '#00ff88' : '#3a3a4a',
                animation: isRunning ? 'pulse 1.5s infinite' : 'none',
              }}
            />
            {isRunning ? 'Tracking Active' : 'Idle'}
          </span>
          <span>MediaPipe Pose · {Object.keys(JOINT_POSITIONS).length} keypoints</span>
          <span>Model: MLP Classifier</span>
          <span>
            Avg confidence:{' '}
            <span className="font-mono" style={{ color: confidenceColor(avgTargetConf) }}>
              {(avgTargetConf * 100).toFixed(0)}%
            </span>
          </span>
        </div>
      </main>

      {/* ── Right Panel ────────────────────────────────────────────── */}
      <aside
        className="flex-shrink-0 flex flex-col gap-5 p-5 overflow-y-auto"
        style={{ width: 272, background: '#10101a', borderLeft: '1px solid #1e1e2e' }}
      >
        {/* Rep progress */}
        <section>
          <p className="text-xs font-semibold uppercase tracking-wider mb-3" style={{ color: '#606080' }}>
            Session Progress
          </p>
          <div className="flex items-end gap-2 mb-2">
            <span className="text-4xl font-bold" style={{ color: '#ffffff' }}>{completedReps}</span>
            <span className="text-base mb-1" style={{ color: '#3a3a5a' }}>/ {targetReps}</span>
          </div>

          {/* Bar */}
          <div className="h-1.5 rounded-full overflow-hidden mb-3" style={{ background: '#1a1a2a' }}>
            <div
              className="h-full rounded-full transition-all duration-500"
              style={{
                width: `${Math.min(100, (completedReps / targetReps) * 100)}%`,
                background: 'linear-gradient(90deg, #00f5d4, #00ff88)',
              }}
            />
          </div>

          {/* Rep dots */}
          <div className="flex flex-wrap gap-1.5">
            {Array.from({ length: targetReps }).map((_, i) => {
              const result = repLog[i];
              const bg =
                result === undefined ? '#1a1a2a' :
                result              ? 'rgba(0,255,136,0.15)' :
                                      'rgba(255,68,68,0.15)';
              const border =
                result === undefined ? '#252535' :
                result              ? '#00ff88' :
                                      '#ff4444';
              const textColor =
                result === undefined ? 'transparent' :
                result              ? '#00ff88' :
                                      '#ff4444';
              return (
                <div
                  key={i}
                  className="w-5 h-5 rounded-full flex items-center justify-center text-xs font-bold"
                  style={{ background: bg, border: `1px solid ${border}`, color: textColor }}
                >
                  {result !== undefined && (result ? '✓' : '✗')}
                </div>
              );
            })}
          </div>

          {accuracy !== null && (
            <p className="text-xs mt-2" style={{ color: '#606080' }}>
              Accuracy:{' '}
              <span className="font-mono" style={{ color: '#c0c0e0' }}>{accuracy.toFixed(0)}%</span>
              <span style={{ color: '#404060' }}> ({correctCount}/{repLog.length})</span>
            </p>
          )}
        </section>

        {/* Last rep feedback */}
        <section>
          <p className="text-xs font-semibold uppercase tracking-wider mb-3" style={{ color: '#606080' }}>
            Last Rep Feedback
          </p>
          {lastRep === undefined ? (
            <div
              className="rounded-xl p-4 text-sm text-center"
              style={{ background: '#1a1a2a', border: '1px solid #252535', color: '#3a3a5a' }}
            >
              No reps yet
            </div>
          ) : (
            <div
              className="rounded-xl p-4"
              style={{
                background: lastRep ? 'rgba(0,255,136,0.06)' : 'rgba(255,68,68,0.06)',
                border:     `1px solid ${lastRep ? '#00ff88' : '#ff4444'}`,
              }}
            >
              <div className="flex items-center gap-2 mb-1">
                <span className="text-lg">{lastRep ? '✓' : '✗'}</span>
                <span
                  className="font-semibold text-sm"
                  style={{ color: lastRep ? '#00ff88' : '#ff4444' }}
                >
                  {lastRep ? 'Correct Form' : 'Form Needs Work'}
                </span>
              </div>
              {poseScore !== null && (
                <p className="text-xs" style={{ color: '#606080' }}>
                  Pose score:{' '}
                  <span className="font-mono" style={{ color: '#c0c0e0' }}>
                    {(poseScore * 100).toFixed(0)}%
                  </span>
                </p>
              )}
            </div>
          )}
        </section>

        {/* Model transparency */}
        <section>
          <p className="text-xs font-semibold uppercase tracking-wider mb-1" style={{ color: '#606080' }}>
            Model Transparency
          </p>
          <p className="text-xs mb-3" style={{ color: '#404060' }}>
            Joint tracking confidence for active exercise
          </p>

          <div className="flex flex-col gap-2.5">
            {exercise.targetJoints.map(joint => {
              const conf = confidence[joint] ?? 0;
              return (
                <div key={joint}>
                  <div className="flex justify-between text-xs mb-1">
                    <span className="capitalize" style={{ color: '#909090' }}>
                      {formatJointName(joint)}
                    </span>
                    <span className="font-mono" style={{ color: confidenceColor(conf) }}>
                      {(conf * 100).toFixed(0)}%
                    </span>
                  </div>
                  <div className="h-1 rounded-full overflow-hidden" style={{ background: '#1a1a2a' }}>
                    <div
                      className="h-full rounded-full transition-all duration-500"
                      style={{ width: `${conf * 100}%`, background: confidenceColor(conf) }}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          <div
            className="mt-4 pt-3 flex justify-between text-xs"
            style={{ borderTop: '1px solid #1e1e2e' }}
          >
            <span style={{ color: '#606080' }}>Avg. confidence</span>
            <span className="font-mono" style={{ color: confidenceColor(avgTargetConf) }}>
              {(avgTargetConf * 100).toFixed(0)}%
            </span>
          </div>

          {/* Legend */}
          <div className="mt-3 flex gap-3 text-xs" style={{ color: '#505070' }}>
            <span className="flex items-center gap-1">
              <span className="w-2 h-2 rounded-full inline-block" style={{ background: '#00ff88' }} />
              High
            </span>
            <span className="flex items-center gap-1">
              <span className="w-2 h-2 rounded-full inline-block" style={{ background: '#ffd600' }} />
              Mid
            </span>
            <span className="flex items-center gap-1">
              <span className="w-2 h-2 rounded-full inline-block" style={{ background: '#ff4444' }} />
              Low
            </span>
          </div>
        </section>
      </aside>
    </div>
  );
}
