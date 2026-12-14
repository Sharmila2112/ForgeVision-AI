# Windows 11 + WSL Ubuntu setup

These steps keep the Windows system and its Python untouched. Each command that installs something is
listed so you can approve it. Nothing here was run on your machine; run it step by step and check the output.

## 1. Memory limit for WSL

Create or edit `%UserProfile%\.wslconfig` on Windows:

```ini
[wsl2]
memory=4GB
processors=4
```

Then run `wsl --shutdown` from Windows and reopen Ubuntu. Your laptop has 8 GB of RAM, so 4 GB for WSL leaves room for Windows and Docker Desktop.

## 2. Python 3.12 in an isolated environment

Your WSL reports Python 3.14. The project targets 3.12 because PyTorch and the pinned packages are tested on it. Install
3.12 next to the system Python, without changing it:

```bash
sudo apt update
sudo apt install -y python3.12 python3.12-venv      # approve: adds packages to WSL only
cd /path/to/forgevision-ai/backend
python3.12 -m venv .venv
source .venv/bin/activate
python --version                                     # expect Python 3.12.x
```

## 3. CPU-only PyTorch

Do not use the default PyPI command: it installs several gigabytes of CUDA libraries that this project does not use.

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2
pip install -r requirements-dev.txt
```

## 4. Node.js 22 with nvm (project-independent)

nvm installs into your home directory and does not touch any system Node.

```bash
curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.3/install.sh | bash   # approve: runs a script from GitHub
source ~/.bashrc
nvm install 22
nvm use 22
node -v                                              # expect v22.x
```

Check the nvm release page before running the install line if you prefer a newer nvm.

## 5. Ollama (optional): check before installing

Ollama may already run on Windows. From WSL, check the Windows host first:

```bash
WIN_HOST=$(ip route show default | awk '{print $3}')
curl -s http://$WIN_HOST:11434/api/tags || echo "not reachable from WSL"
which ollama || echo "ollama CLI not installed in WSL"
```

If the first command returns JSON, use it: set `FV_OLLAMA_BASE_URL=http://<that host>:11434`. Ollama only needs to be
reachable on localhost for the Docker stack to use it, so install a copy in WSL only if the check fails and you want one.
Ollama is optional: the app works without it.

## 6. Docker Desktop

Install Docker Desktop with the WSL 2 backend and enable integration for Ubuntu. Then, from the repository root:

```bash
cp .env.example .env        # open .env and set FV_DB_PASSWORD to a value of your own
docker compose config -q    # checks the file without starting anything
docker compose up --build
```

Services are bound to 127.0.0.1 only. Compose memory limits total about 3 GB (database 512 MB, backend 2 GB, frontend 512 MB).

## 7. Training

Do not train on this laptop: it has no NVIDIA GPU and 8 GB of memory. Train on Colab or Kaggle (see TODO.md), then copy the
output folder into `backend/models/` and run `python scripts/import_experiments.py --models models`.
