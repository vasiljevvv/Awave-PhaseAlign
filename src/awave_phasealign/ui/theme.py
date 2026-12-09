APP_STYLESHEET = r"""
QMainWindow, QWidget#root { background:#0b1018; color:#e8edf5; font-family:"Segoe UI Variable","Segoe UI",sans-serif; font-size:10pt; }
QWidget#sidebar { background:#0e1520; border-right:1px solid #202b3a; }
QLabel#brand { color:#f3f6fb; font-size:18pt; font-weight:750; letter-spacing:1px; }
QLabel#brandAccent { color:#42d7b6; font-size:8pt; font-weight:700; letter-spacing:2px; }
QLabel#pageTitle { color:#f4f7fb; font-size:23pt; font-weight:700; }
QLabel#subtitle,QLabel#muted { color:#8798ab; }
QFrame#card { background:#121b28; border:1px solid #233145; border-radius:14px; }
QFrame#cardRaised { background:#162232; border:1px solid #2a3a50; border-radius:14px; }
QLabel#cardTitle { color:#cbd6e4; font-size:10pt; font-weight:650; }
QLabel#value { color:#f4f7fb; font-size:19pt; font-weight:700; }
QLabel#good { color:#42d7b6; font-weight:650; }
QLabel#warn { color:#f3bb62; font-weight:650; }
QPushButton { background:#1b2939; color:#dce5ef; border:1px solid #30445c; border-radius:9px; padding:9px 14px; font-weight:600; }
QPushButton:hover { background:#24364b; border-color:#42a996; }
QPushButton:pressed { background:#142131; }
QPushButton:disabled { color:#586779; background:#141d29; border-color:#253142; }
QPushButton#primary { background:#16a98f; color:#071712; border:1px solid #27c7a8; }
QPushButton#primary:hover { background:#28c5a5; }
QPushButton#nav { background:transparent; border:none; border-radius:9px; text-align:left; padding:12px 14px; color:#91a0b2; }
QPushButton#nav:hover { background:#172434; color:#eef4fa; }
QPushButton#nav:checked { background:#173a3a; color:#55dfbd; border:1px solid #24564f; }
QComboBox { background:#0d1622; color:#e6edf6; border:1px solid #2a3a4d; border-radius:8px; padding:9px 10px; min-height:20px; }
QComboBox:hover { border-color:#2fb99d; }
QComboBox::drop-down { border:none; width:28px; }
QComboBox QAbstractItemView { background:#121d2b; color:#e6edf6; selection-background-color:#1d5b54; border:1px solid #30445c; }
QToolTip { background:#182637; color:#eff5fb; border:1px solid #3a526b; padding:6px; }
QStatusBar { background:#0d141e; color:#8494a7; border-top:1px solid #202b3a; }
"""