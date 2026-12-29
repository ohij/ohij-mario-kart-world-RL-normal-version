# Mario Kart World RL · Nintendo Switch 2

[한국어](#한국어) · [English](#english)

## 한국어

실제 Nintendo Switch 2에서 실행되는 Mario Kart World를 화면 기반 DQN으로 주행하는 Windows 프로젝트입니다. 캡처 프레임으로 행동을 고르고 ESP32-S3를 통해 USB 컨트롤러 입력을 보냅니다. HUD와 미니맵에서 진행도와 주행 이벤트를 추정해 보상을 계산합니다.

### 1. PC 환경 설정

Windows x64와 Python 3.10을 기준으로 합니다. Git과 Python을 설치한 후 저장소를 복제하고 가상환경을 만듭니다. 아래 테스트에는 콘솔이나 컨트롤러가 필요 없습니다. PowerShell에서 가상환경 활성화가 제한되면 명령 프롬프트에서 `.venv\Scripts\activate.bat`를 실행한 뒤 해당 창에서 설치와 실행을 이어갑니다.

```powershell
git clone https://github.com/ohij/ohij-mario-kart-world-RL-normal-version.git
cd ohij-mario-kart-world-RL-normal-version
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

실기를 사용하려면 Windows용 FFmpeg를 설치하고 `ffmpeg.exe`가 들어 있는 `bin` 폴더를 `PATH`에 추가합니다. CUDA를 사용하려면 Python과 NVIDIA 드라이버에 맞는 PyTorch 휠을 같은 가상환경에 설치합니다. 확인한 환경은 Python 3.10.6, PyTorch 2.7.1+cu128, RTX 4070 Ti입니다. 기본값 `device: auto`는 CUDA 사용이 가능하면 GPU를, 그 외에는 CPU를 선택합니다. [Git](https://git-scm.com/install/windows) · [Python](https://www.python.org/downloads/windows/) · [FFmpeg](https://ffmpeg.org/download.html) · [PyTorch](https://pytorch.org/get-started/locally/) · [PyTorch 2.7.1](https://pytorch.org/get-started/previous-versions/)

```powershell
ffmpeg -version
ffmpeg -hide_banner -list_devices true -f dshow -i dummy
python -m serial.tools.list_ports -v
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

DirectShow 나열 명령은 `dummy` 입력을 사용하므로 장치 목록 출력 뒤에 입력 열기 오류가 나올 수 있습니다. 영상 장치 목록에서 `StreamLine Mini+ GC311G2`를 찾습니다.

### 2. 캡처보드와 ESP32-S3 연결

| 신호 | 연결 |
| --- | --- |
| 영상 | Switch 2 독 HDMI OUT → GC311G2 HDMI IN → GC311G2 USB → Windows PC |
| PC 명령 | Windows PC USB → ESP32-S3 `COM/UART` |
| 컨트롤러 입력 | ESP32-S3 `USB/OTG` → Switch 2 독 USB |

USB 데이터 케이블을 사용합니다. 호환 기준은 CH343이 달린 듀얼 USB ESP32-S3와 GC311G2입니다. 장치 관리자에서 **포트(COM 및 LPT)** 에 CH343이 보이는지 확인합니다. 열거되지 않으면 케이블과 단자를 확인하고 CH343 드라이버를 설치합니다. 캡처 코드는 DirectShow에서 위 장치 이름을 찾아 1280×720, 60 FPS 모드를 요청합니다. 다른 캡처보드를 쓰려면 장치 선택과 화면 보정을 점검합니다. [캡처 코드](bridge/switch_view.py)

### 3. 컨트롤러 펌웨어와 콘솔 설정

1. `PA-SerialPrograms-Windows-x64-0.71.6-20261029.zip`을 풀고 `Firmware/PABotBase2-ESP32-S3-2026101400.bin`을 찾습니다. 배포 패키지에 이 파일이 들어 있는 것을 확인했습니다. 코드는 펌웨어 `2026101400`, 프로토콜 `2026061806`과 `NS2: Wired Controller` 모드 `0x1010`을 확인합니다. [호환성 검사](bridge/pabb2.py)
2. PC에 ESP32-S3의 `COM/UART` 쪽을 연결합니다. Espressif Flash Download Tool에서 `ESP32-S3` → `Develop` → `UART`를 선택합니다. BIN 행을 체크하고 오프셋 `0x0`, 해당 COM 포트, 플래시 속도 `460800`을 지정한 뒤 `Start`를 누릅니다. 완료되면 보드의 `EN` 또는 `RESET`을 눌러 재부팅합니다. 이 프로젝트의 실행 시 통신 속도는 `921600`입니다.
3. Switch 2의 **설정 → 컨트롤러 관련 메뉴(영문 Controllers & Accessories) → Pro 컨트롤러 유선 통신**을 켭니다. SerialPrograms의 **Virtual Console**에서 `Serial: PABotBase2`, 본인 COM 포트, `NS2: Wired Controller`를 선택하고 **컨트롤러 → 잡는 방법/순서 변경** 화면을 열고 Virtual Console 영상에 포커스를 둔 뒤 Enter를 눌러 유선 패드 등록을 확인합니다. 확인 후 SerialPrograms를 종료해 COM을 비웁니다.

[SerialPrograms v0.71.6](https://github.com/PokemonAutomation/ComputerControl/releases/tag/v0.71.6-beta) · [ESP32-S3 setup](https://pokemonautomation.github.io/SetupGuide/Controllers/Controller-ESP32-S3.html) · [Espressif Flash Download Tool](https://dl.espressif.com/public/flash_download_tool.zip) · [WCH CH343 driver](https://www.wch.cn/downloads/CH343SER_EXE.html) · [Controller modes](https://pokemonautomation.github.io/SetupGuide/ControllerGuide.html) · [Nintendo 유선 컨트롤러 설정](https://en-americas-support.nintendo.com/app/answers/detail/a_id/26315/p/1076)

### 4. 게임 화면과 첫 실행

1. Switch 2 시스템 언어를 **한국어**로 설정합니다. 게임은 **오프라인 타임어택 → 마리오브라더스 서킷 → 스우푸 → 마하레이서 → 150cc**로 맞춥니다. 스마트 핸들, 자동 가속, 자이로를 모두 끕니다. HOME에서 시작하는 경로는 Mario Kart World가 맨 왼쪽 타일에 있는 배치를 사용합니다. [실험 조건](bridge/conditions20.json) · [화면 인식 설정](bridge/startup19/route.json)
2. 캡처보드를 쓰는 OBS 소스 등 다른 영상 프로그램과 COM을 점유한 프로그램을 닫습니다. 아래 예시의 `COM5`를 실제 포트로, 일련번호를 `python -m serial.tools.list_ports -v`의 `SER=` 값으로 바꿉니다. 새 PowerShell을 열면 환경변수를 다시 설정합니다. `Check.cmd`는 장치 목록과 설정을 출력하고, `Screen.cmd`는 콘솔에 입력을 보내지 않고 캡처 화면의 상태를 판독합니다.

```powershell
$env:MKW_RL_COM_PORT = 'COM5'
$env:MKW_RL_CONTROLLER_SERIAL = 'REPLACE_WITH_YOUR_CH343_SERIAL'
.\Check.cmd
.\Screen.cmd
```

3. **컨트롤러 → 잡는 방법/순서 변경** 화면에서 1P 슬롯을 비운 다음, 아래 명령으로 30초짜리 에피소드 한 번을 실행합니다. 패드 등록, 출발선 인식, 입력 전송과 세션 경로 출력을 확인합니다.

```powershell
.\Run_Current.cmd --episodes 1 --seconds 30 --telemetry
```

패드가 이미 1P에 등록돼 있다면 출발선에서 `--start grid`, 진행 중이거나 일시정지·재도전 화면에서는 `--start resume`을 붙일 수 있습니다. 중단하려면 `Ctrl+C`를 한 번 누르고 저장이 끝날 때까지 기다립니다.

### 학습, 평가, 디버깅

```powershell
.\Run_Current.cmd --episodes 50 --seconds 30 --telemetry
.\Run_Random.cmd --episodes 10 --seconds 30
.\Run_Evaluation.cmd --episodes 10 --seconds 30
```

`train`은 활성 세션에서 모델과 경험을 읽어 재개합니다. `Reset_Simple_RL.cmd`는 기존 세션을 보존한 채 새 학습 ID를 만듭니다. `random`은 별도의 무작위 기준선이며, `eval`은 갱신 기록이 있는 체크포인트에서 탐색을 끄고 평가합니다. `Run_Explore.cmd`는 저장 경로 앞부분을 재현하는 별도 실험이며 `python main.py eval-explore`로 평가할 수 있습니다.

같은 코스와 제한 시간에서 진행도, 유효 전이 비율, 복구 횟수, 완주율을 비교합니다. `peak`는 미니맵을 기준으로 한 3랩 전체 대비 최대 추정 진행도입니다. `--telemetry`를 사용하고 별도 터미널에서 대시보드를 열면 `http://127.0.0.1:18766/`에서 프레임, HID 입력, Q값, 보상 항목과 전이 제외 사유를 함께 볼 수 있습니다. 일반 주행 MP4도 모두 보관하려면 `--keep-video`를 붙입니다.

```powershell
.\Dashboard.cmd
```

아래 진단 명령은 대시보드와 별도의 터미널에서 실행합니다.

```powershell
.\Stats.cmd
python main.py audit --video 'C:\path\to\run.mp4'
python verify_replay.py
python main.py --help
```

`audit`는 기존 영상에서 미니맵 진행도와 관측 유효율을 점검합니다. `verify_replay.py`는 유효 경험 64개 이상이 있는 학습 리플레이를 읽어 최대 512개 전이로 임시 학습과 체크포인트 복원을 검증합니다.

### 코드와 데이터 읽기

| 파일 | 역할 |
| --- | --- |
| [`main.py`](main.py), [`hardware.py`](hardware.py), [`bridge/`](bridge/) | CLI, 캡처, 컨트롤러, 메뉴 인식과 재시도 |
| [`runner.py`](runner.py), [`learner.py`](learner.py) | 실기 주행 루프, DQN과 SQLite 리플레이 |
| [`progress.py`](progress.py), [`driving_events.py`](driving_events.py), [`bridge/finish.py`](bridge/finish.py) | 진행도, 보상 이벤트, 3랩 완주 확인 |
| [`sessions.py`](sessions.py), [`telemetry.py`](telemetry.py), [`dashboard.py`](dashboard.py) | 체크포인트·로그 저장, 텔레메트리, 읽기 전용 대시보드 |
| [`tests/`](tests/), [`prompt_evals/`](prompt_evals/) | 코드 회귀 테스트와 개발 프롬프트 평가 |

모델 입력은 84×84 회색조 프레임 네 장입니다. 21개 행동의 Q값을 계산하며 유효 전이 5,000건부터 기본 4건마다 업데이트합니다. 보상은 `100 × 진행도 변화 − 0.002`를 바탕으로 브레이크, 오프로드, 복구, R 입력과 검증된 완주를 반영합니다. 미니맵은 진행도 추정치이며 관측이 불확실한 전이는 저장에서 제외합니다. [학습과 보상 기본값](config.yaml)

세션 기본 위치는 `local_data/simple_rl/sessions/<그룹>/<세션 ID>/`이며 `config.yaml`의 `storage`로 변경할 수 있습니다. `checkpoints/latest.pt`에는 모델과 옵티마이저 상태를, `replay_buffer/memory.sqlite`에는 경험을 저장합니다. `metrics.jsonl`과 `episodes/`에는 요약과 행동 로그가, `best_runs/`와 `evaluation/`에는 대표 주행과 평가 자료가 쌓입니다.

### 자주 겪는 문제

| 증상 | 확인할 항목 |
| --- | --- |
| COM 연결이나 패드 등록 실패 | ESP32-S3 단자 방향, 장치 일련번호, `NS2: Wired Controller` 모드, 펌웨어 ID와 COM 점유 상태를 확인합니다. |
| 영상 없음 | HDMI 입력, GC311G2의 USB 연결, DirectShow 장치 이름과 OBS 점유를 확인합니다. |
| `unknown` 화면 | 한국어 UI와 실험 조건을 확인합니다. 저장된 `unknown_screen_*.jpg`를 보정 화면과 대조하고, 이미 등록된 패드로 출발선에서 다시 시도할 수 있습니다. |
| `updates 0` | 유효 전이 수가 `warmup`에 도달했는지 확인합니다. 관측 유효율이 낮으면 HUD와 미니맵 인식을 확인합니다. |
| CPU만 사용 | 같은 가상환경에서 `torch.cuda.is_available()`와 설치한 PyTorch 휠을 확인합니다. |

실기에서 화면 캡처, 입력 전송, 경험 저장과 GPU 업데이트를 확인했습니다. 목표는 3랩을 안정적으로 완주한 뒤 같은 조건의 타임어택 세계 기록에 도전하는 것입니다. 게임과 펌웨어는 별도로 준비합니다.

---

## English

A Windows reinforcement-learning project that drives Mario Kart World on a physical Nintendo Switch 2. A pixel-based DQN chooses actions from captured frames. An ESP32-S3 sends USB controller input, and HUD and minimap observations supply progress and driving-event rewards.

### 1. Set up the PC

The tested setup uses 64-bit Windows and Python 3.10. Install Git and Python, then clone the repository and create a virtual environment. The tests below can run without a console or controller. If PowerShell blocks environment activation, run `.venv\Scripts\activate.bat` in Command Prompt and continue in that shell.

```powershell
git clone https://github.com/ohij/ohij-mario-kart-world-RL-normal-version.git
cd ohij-mario-kart-world-RL-normal-version
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

For console capture and video tools, install a Windows FFmpeg build and add its `bin` directory to `PATH`. To use an NVIDIA GPU, install a CUDA-enabled PyTorch wheel compatible with your Python version and GPU driver in the same virtual environment. The tested environment used Python 3.10.6, PyTorch 2.7.1+cu128 and an RTX 4070 Ti. With `device: auto`, the program selects CUDA when available and otherwise uses the CPU. [Git](https://git-scm.com/install/windows) · [Python](https://www.python.org/downloads/windows/) · [FFmpeg](https://ffmpeg.org/download.html) · [PyTorch](https://pytorch.org/get-started/locally/) · [PyTorch 2.7.1](https://pytorch.org/get-started/previous-versions/)

```powershell
ffmpeg -version
ffmpeg -hide_banner -list_devices true -f dshow -i dummy
python -m serial.tools.list_ports -v
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The DirectShow listing command uses a dummy input, so an input-open error can appear after the device list. Look for `StreamLine Mini+ GC311G2` among the video devices.

### 2. Connect the capture card and ESP32-S3

| Signal | Cable path |
| --- | --- |
| Video | Switch 2 dock HDMI OUT → GC311G2 HDMI IN → GC311G2 USB → Windows PC |
| PC commands | Windows PC USB → ESP32-S3 `COM/UART` |
| Controller input | ESP32-S3 `USB/OTG` → Switch 2 dock USB |

Use USB data cables. The supported hardware profile uses a dual-USB ESP32-S3 board with a CH343 bridge and a GC311G2 capture card. Look for CH343 under **Ports (COM & LPT)** in Device Manager. If it does not appear, check the cable and port and install the CH343 driver. The capture code looks for the DirectShow device name above and requests 1280×720 at 60 FPS. A different capture card requires checking device selection and screen calibration. [Capture code](bridge/switch_view.py)

### 3. Flash the controller and configure the Switch

1. Extract `PA-SerialPrograms-Windows-x64-0.71.6-20261029.zip` and locate `Firmware/PABotBase2-ESP32-S3-2026101400.bin`. This file was verified in the distribution package. The code checks firmware `2026101400`, protocol `2026061806`, and `NS2: Wired Controller` mode `0x1010`. [Compatibility checks](bridge/pabb2.py)
2. Connect the ESP32-S3 `COM/UART` port to the PC. In the Espressif Flash Download Tool, select `ESP32-S3` → `Develop` → `UART`. Enable the BIN row, set offset `0x0`, select the board's COM port, set the flash speed to `460800`, and click `Start`. Press `EN` or `RESET` on the board after flashing. The project uses `921600` at runtime.
3. On the Switch 2, enable **System Settings → Controllers & Accessories → Pro Controller Wired Communication**. In the SerialPrograms **Virtual Console**, select `Serial: PABotBase2`, your COM port, and `NS2: Wired Controller`. Open **Controllers → Change Grip/Order**, focus the Virtual Console video pane, and press Enter to verify wired registration. Close SerialPrograms afterward to release the COM port.

[SerialPrograms v0.71.6](https://github.com/PokemonAutomation/ComputerControl/releases/tag/v0.71.6-beta) · [ESP32-S3 setup](https://pokemonautomation.github.io/SetupGuide/Controllers/Controller-ESP32-S3.html) · [Espressif Flash Download Tool](https://dl.espressif.com/public/flash_download_tool.zip) · [WCH CH343 driver](https://www.wch.cn/downloads/CH343SER_EXE.html) · [Controller modes](https://pokemonautomation.github.io/SetupGuide/ControllerGuide.html) · [Nintendo wired controller settings](https://en-americas-support.nintendo.com/app/answers/detail/a_id/26315/p/1076)

### 4. Prepare the game and run the first episode

1. Set the Switch 2 system language to **Korean**. Use **offline Time Trial → Mario Bros. Circuit → 스우푸 → 마하레이서 → 150cc**. The character and vehicle names are shown as they appear in the calibrated Korean UI. Disable Smart Steering, Auto-Accelerate, and gyro controls. The automated HOME route expects Mario Kart World in the leftmost tile. [Run conditions](bridge/conditions20.json) · [Menu recognition profile](bridge/startup19/route.json)
2. Close OBS sources or other programs using the capture card, and release the board's COM port. Replace the example `COM5` with your port and set the serial number to the `SER=` value from `python -m serial.tools.list_ports -v`. Set both variables again in a new PowerShell session. `Check.cmd` prints device and configuration information. `Screen.cmd` identifies the current capture screen without sending controller input.

```powershell
$env:MKW_RL_COM_PORT = 'COM5'
$env:MKW_RL_CONTROLLER_SERIAL = 'REPLACE_WITH_YOUR_CH343_SERIAL'
.\Check.cmd
.\Screen.cmd
```

3. Open **Controllers → Change Grip/Order** and free the player-one slot. Run the command below for one 30-second episode. Check that the controller registers, the starting grid is recognized, inputs are sent, and the console prints a session path.

```powershell
.\Run_Current.cmd --episodes 1 --seconds 30 --telemetry
```

If the controller is already registered as player one, add `--start grid` at the starting grid or `--start resume` from a race, pause, or retry screen. To stop, press `Ctrl+C` once and wait for the save to finish.

### Training, evaluation, and debugging

```powershell
.\Run_Current.cmd --episodes 50 --seconds 30 --telemetry
.\Run_Random.cmd --episodes 10 --seconds 30
.\Run_Evaluation.cmd --episodes 10 --seconds 30
```

`train` resumes the active model and replay buffer. `Reset_Simple_RL.cmd` creates a new training session ID and preserves the previous session. `random` runs a separate random baseline. `eval` uses a checkpoint with training updates and disables exploration. `Run_Explore.cmd` is a separate experiment that replays a saved action prefix, and `python main.py eval-explore` evaluates it.

Use the same course and time limit when comparing policies. Report progress, valid-transition coverage, recovery events, and completion rate together. `peak` is the estimated furthest progress across all three laps based on the minimap. Run training with `--telemetry` and start the dashboard in a separate terminal. At `http://127.0.0.1:18766/`, inspect frames, actual HID input, Q-values, reward components, and why transitions were excluded. Use `--keep-video` to retain full MP4s for ordinary episodes.

```powershell
.\Dashboard.cmd
```

Run the following diagnostics in a separate terminal from the dashboard.

```powershell
.\Stats.cmd
python main.py audit --video 'C:\path\to\run.mp4'
python verify_replay.py
python main.py --help
```

`audit` checks minimap progress and observation coverage on an existing recording. `verify_replay.py` reads a training replay with at least 64 valid experiences, uses up to 512 transitions in a temporary training run, and verifies checkpoint restoration.

### Source and data layout

| Files | Responsibility |
| --- | --- |
| [`main.py`](main.py), [`hardware.py`](hardware.py), [`bridge/`](bridge/) | CLI, capture, controller, menu recognition and retries |
| [`runner.py`](runner.py), [`learner.py`](learner.py) | Physical-console rollout loop, DQN, and SQLite replay |
| [`progress.py`](progress.py), [`driving_events.py`](driving_events.py), [`bridge/finish.py`](bridge/finish.py) | Progress, reward events, and three-lap finish verification |
| [`sessions.py`](sessions.py), [`telemetry.py`](telemetry.py), [`dashboard.py`](dashboard.py) | Checkpoints and logs, telemetry, and a read-only local dashboard |
| [`tests/`](tests/), [`prompt_evals/`](prompt_evals/) | Regression tests and development prompt evaluation |

The model receives four 84×84 grayscale frames and scores 21 actions. By default, updates begin after 5,000 valid transitions and run every four transitions. The base reward is `100 × change in progress − 0.002`, with adjustments for braking, off-track driving, recovery, R-button input, and a verified finish. Minimap progress is an estimate, and uncertain observations are excluded from replay. [Training and reward defaults](config.yaml)

Sessions are stored under `local_data/simple_rl/sessions/<group>/<session ID>/` by default. Change `storage` in `config.yaml` to select another location. `checkpoints/latest.pt` stores the model and optimizer state, and `replay_buffer/memory.sqlite` stores experience. `metrics.jsonl` and `episodes/` contain summaries and per-action logs. Look in `best_runs/` and `evaluation/` for selected recordings and evaluation results.

### Troubleshooting

| Symptom | Check |
| --- | --- |
| COM connection or controller registration fails | Check the ESP32-S3 port assignments, your serial number, `NS2: Wired Controller` mode, firmware ID, and whether another program holds the COM port. |
| No video | Check HDMI input, the GC311G2 USB connection, the DirectShow device name, and whether OBS is holding the capture device. |
| Screen is `unknown` | Check the Korean UI and run conditions. Compare the saved `unknown_screen_*.jpg` with the reference screens. With a registered controller, try starting from the verified grid. |
| `updates 0` | Check the number of valid transitions against `warmup`. If coverage is low, inspect HUD and minimap recognition. |
| CPU only | Check `torch.cuda.is_available()` and the installed PyTorch wheel in the active virtual environment. |

Capture, input transmission, experience storage, and GPU updates have been verified on physical hardware. The experimental goal is to complete three laps reliably and then challenge the time-trial world record under the same conditions. Obtain the game and board firmware separately.
