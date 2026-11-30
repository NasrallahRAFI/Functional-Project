# Design System · CNN V6.0 Live Monitor

## Surface and audience

An Operate surface for the project owner. The task is starting a local microphone monitor and reading its current provisional drone status.

## Visual language

Match the current project monitor: a pale blue-gray full-width workspace, dark ink, precise blue signal color, thin rules, compact monospaced telemetry labels, and a clean sans-serif heading. Keep the waveform and three-second frequency display on the left and the current status on the right. Use red only for the positive candidate state and errors.

## Interaction and motion

The primary flow is start, grant microphone permission, receive the first decision after one 0.496-second window, watch per-window scores, then stop. Make capture warmup, ready, error, quiet-input, and stopped states explicit. The three-second frequency display is independent of model input. Use only brief ease-out press feedback; honor reduced-motion preferences.

## Accessibility and responsive behavior

Keep semantic landmarks, keyboard-accessible start/stop controls, visible focus, live result announcements, and a mobile layout that stacks the signal and result without horizontal overflow.
