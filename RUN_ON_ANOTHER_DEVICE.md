# Running the Dairy Digital Twin on another computer

This folder contains the full project with all results already computed. You do **not** need to rerun the
simulation to see the dashboard. Steps 1–4 take about 5 minutes.

## What you need

- **Python 3.11 or 3.12** (3.11 tested). Newer versions (3.13, 3.14) cannot install the pinned NumPy 1.x.
  Download it from https://www.python.org/downloads/.
  On Windows, tick **"Add python.exe to PATH"** in the installer.
- An internet connection **for the install step only**. The dashboard itself works offline.
- A current browser: Chrome, Edge, Firefox or Safari.
- About 1 GB of free disk space for the Python packages.

## 1. Unzip

Unzip `dt_submission.zip` to a folder, for example `C:\dairy\dt` (Windows) or `~/dairy/dt` (Mac or Linux).
Open a terminal **inside that folder**:

- **Windows:** open the folder in File Explorer, click the address bar, type `powershell` and press Enter.
- **Mac:** right-click the folder in Finder → *New Terminal at Folder*.
- **VS Code:** *File → Open Folder…*, then *Terminal → New Terminal*.

Check you are in the right place: the folder should contain `run_all.py`, `requirements.txt` and the
folders `dashboard`, `dtwin` and `outputs`.

## 2. Create a Python environment (one time)

**Windows (PowerShell):**
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```
If the second line fails with *"running scripts is disabled on this system"*, run this once, then repeat
the second line:
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

**Mac or Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

Your prompt now starts with `(.venv)`.

## 3. Install the packages (one time)

```bash
pip install -r requirements-dev.txt   # or requirements.txt for just the dashboard
```

This takes 2–4 minutes. If it fails on `pysd` or `playwright`, you can skip them: they are optional.
```bash
pip install numpy pandas pyarrow plotly streamlit pytest
```

## 4. Open the dashboard

```bash
streamlit run dashboard/app.py
```

Your browser opens at **http://localhost:8501**. If it does not, paste that address into the browser.
Use the sidebar to pick a **scenario** and a **policy**.

The second tab, **Live city**, is the animated view:
- Click the map once, then press **Space** to play or pause.
- **← / →** step one day; **Shift + ← / →** step one week.
- **1–5** fly to a hub; **0** shows the whole city; **F** shows the frame rate.
- Turn on **Compare with…** above the map to see two policies side by side.

To stop the dashboard, press **Ctrl + C** in the terminal.

## Every time after that

Open a terminal in the folder, activate the environment, and start the dashboard:

| | Windows | Mac / Linux |
|---|---|---|
| activate | `.\.venv\Scripts\Activate.ps1` | `source .venv/bin/activate` |
| start | `streamlit run dashboard/app.py` | `streamlit run dashboard/app.py` |

## Optional

| Command | What it does | Time |
|---|---|---|
| `pytest -q` | runs the tests (123 pass, 2 skipped: the S1-S5 scenario tables, see docs/TWIN_V2.md) | ~1 min |
| `python scripts/build_live.py` | rebuilds the Live city data (`outputs/live/`) if it is missing | ~1–5 min |
| `python run_all.py --quick` | quick rerun of the whole pipeline; **overwrites `outputs/`** with a small test run | ~2 min |
| `python run_all.py` | full pipeline; **overwrites `outputs/`** | 30 min to 2 h |
| `python scripts/check_live_acceptance.py` | numeric checks of the Live city view | ~1 min |

Do not run `run_all.py` unless you mean to replace the results: the dashboard shows whatever is in
`outputs/`.

## If something goes wrong

| Problem | Fix |
|---|---|
| `py` or `python` is not recognised | Python is not installed or not on PATH. Reinstall it with "Add to PATH" ticked, then open a **new** terminal. On Mac use `python3`. |
| `streamlit` is not recognised | The environment is not active. Run the activate line from step 2 again. |
| "No simulation outputs found" | You are not in the `dt` folder, or `outputs/` was not copied. |
| Live city tab says "Live data not built yet" | Click the **Build** button in the tab, or run `python scripts/build_live.py`. |
| Live city map stays blank or says WebGL is unavailable | Turn on hardware acceleration in the browser settings, or try Chrome or Edge. |
| Port 8501 already in use | `streamlit run dashboard/app.py --server.port 8502`, then open http://localhost:8502 |

## The live twin (v2) and its mirror in the Live city viewer

After the setup above (the same `.venv` and `pip install -r requirements.txt`, which also installs gymnasium,
stable-baselines3, torch, scikit-learn and pyyaml):

```bash
python run_all.py --skip-agent     # uses the trained agents in outputs/agent_ppo_run*.zip (about 3.5-4 h)
python run_all.py                  # also retrains the three agents first (about +4.5 h)
streamlit run dashboard/app.py     # sidebar: "Live twin" (the cockpit); "Live city" is the second tab of the main page
```

In the cockpit, *City view of reality* renders this session's reality run in the same Live city viewer
(`LiveTwin.mirror_payload()` -> `dashboard.live.payload.from_engine` + a Diagnosis report); the viewer's side panel then
shows a **Diagnosis** tab with the twin's situation, plan and unreachable goals for the day on the clock. The About tab
says where the run's parameters came from (hidden-truth reality, real weather if chosen, injected events).

Notes for this machine type:
* NumPy stays on 1.x (pysd and the torch build need it), so `pyarrow` is pinned to 17.x.
* TensorBoard import warnings printed by stable-baselines3 are harmless (it is not used).
