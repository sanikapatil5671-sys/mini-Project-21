Traffic Signal Color Detection - Fixed Version

IMPORTANT FIX:
Your error was from matplotlib import on Python 3.14:
ImportError: cannot import name 'ft2font'
This fixed app does NOT import matplotlib at startup, so the project runs even if matplotlib is broken.
Matplotlib is only optional for /chart.png.

VS Code Run Commands:
1) Open this folder in VS Code
2) Open Terminal
3) Run:
   python -m venv .venv
   .venv\Scripts\activate
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   python app.py
4) Browser open:
   http://127.0.0.1:5000

Optional Matplotlib:
If you want Matplotlib chart route:
   pip install -r requirements_optional_matplotlib.txt
If Python 3.14 gives same matplotlib error, use Python 3.12 for best compatibility.

Features:
- Single main code file: app.py
- HTML/CSS/JavaScript inside app.py
- Flask web app
- OpenCV + NumPy detection
- SQLite history database
- Pandas CSV export if available
- Matplotlib optional chart
- Tkinter optional GUI: python app.py --gui
