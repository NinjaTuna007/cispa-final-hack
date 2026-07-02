# Cluster access & submission — CISPA European Championship Finals

This is the **finals-specific**, verified reference for getting onto compute
and submitting solutions. It supersedes the general JuDoor/JURECA walkthrough
slides from the earlier Stockholm regional round (different tasks, different
leaderboard server) — those slides are still correct for the *account setup
mechanics* (JuDoor/MFA/SSH keys), just not for task IDs or the submission
server. `Hackathon_Setup Finale.md` in this repo's root is the organizers'
original finals setup doc; this file expands on it with what we've actually
verified against the live cluster.

**Team:** SeeWeedZ · **Table number:** 99 · **JuDoor/JURECA project:** `training2625`

## 1. One-time human setup (per person — cannot be automated)

MFA and web forms mean a human has to do this once per teammate; an agent
can't complete any of these steps.

1. Register a JuDoor account: https://judoor.fz-juelich.de/login
2. Enable MFA (TOTP) on the account — required for every future SSH login.
3. Join the team's project: https://judoor.fz-juelich.de/projects/join/training2625
4. Sign the JURECA usage agreement (shown on your JuDoor account page under "Systems").
5. Generate an ed25519 key if you don't already have one — JuDoor rejects RSA:
   ```bash
   ssh-keygen -t ed25519 -C "your_email@example.com"
   ```
6. On your JuDoor account page → JURECA → "Manage SSH-keys", upload the
   public key with a `from="..."` clause restricted to your network (JuDoor
   suggests a range based on your current IP — narrow it further if you're
   not on a static IP/VPN). Wait up to ~15 minutes for it to propagate.

## 2. SSH access

The SSH alias is already set up in `~/.ssh/config` as **`cispa`**:

```
Host cispa
  HostName jureca.fz-juelich.de
  User <your JuDoor username>
  IdentityFile ~/.ssh/id_ed25519
  MACs hmac-sha2-256-etm@openssh.com
  ControlMaster auto
  ControlPath ~/.ssh/sockets/%r@%h-%p
  ControlPersist 4h
```

One-time local prerequisite: `mkdir -p ~/.ssh/sockets && chmod 700 ~/.ssh/sockets`

Verified working: `ssh cispa "hostname; whoami; sinfo"` returns the JURECA
login node and the full partition list (`dc-gpu`, `dc-gpu-devel`, `dc-cpu`, etc.).

### TOTP + AI agents — read this before scripting anything

Every **fresh** SSH connection to JURECA prompts for a TOTP code
interactively. An agent cannot generate or supply this — only a human with
the authenticator app can. The `ControlMaster`/`ControlPersist` settings above
are the workaround: once a human runs `ssh cispa` manually and clears the TOTP
prompt, that authenticated connection is multiplexed and reused by every
subsequent `ssh cispa <command>` (including ones run by an agent) for up to 4
hours without hitting MFA again.

**Agent operating rule — check before every cluster command:**
```bash
ssh -O check cispa
```
- `Master running (pid=...)` → proceed non-interactively.
- Anything else (error, "No such file") → **stop and ask the human** to run
  `ssh cispa` themselves first. Do not attempt to route around MFA any other way.

**Login-shell gotcha:** `jutil` and other cluster tooling are bash functions
loaded from the login shell's profile — a plain `ssh cispa "jutil ..."` will
fail with `jutil: command not found`. Wrap commands in a login shell:
```bash
ssh cispa "bash -lc 'jutil env activate -p training2625 && sinfo'"
```

## 3. Team roles on JURECA — done

**Owner: `upadhyay2`.** Ran `hackathon_setup.sh` on 2026-07-02, which created
`/p/scratch/training2625/upadhyay2/SeeWeedZ/`, locked the owner directory down
via ACLs (`group::---`, `other::---`, named-user `rwx` only), and downloaded
the three task datasets. Teammate usernames (`grover4`, `nordqvist1`, `yu18`)
were added to the ACL directly (`setfacl`, no sudo needed) as soon as they
were known — see `cluster/team_config.sh`'s `JURECA_TEAMMATES`.

**Teammates:** once you can SSH in yourself (see sections 1-2 above for your
own one-time JuDoor/MFA setup), run:
```bash
cd /p/scratch/training2625/upadhyay2
source teammate.sh   # OWNER=upadhyay2, TEAM_FOLDER=SeeWeedZ already filled in
```
This activates the project, exports the shared `uv`/HuggingFace cache paths,
and installs `uv` for you if it's missing. Then:
```bash
cd /p/scratch/training2625/upadhyay2/SeeWeedZ/<dataset-name>
source .venv/bin/activate
```

If a new teammate needs to be added later, either re-run the Owner's
`hackathon_setup.sh` with the updated `TEAMMATE_*` list (safe — re-running
skips already-downloaded data and just re-applies ACLs), or have the Owner
run the same `setfacl -m u:<username>:rwx ...` / `-R` / `-d` commands by hand
against `/p/scratch/training2625/upadhyay2`.

## 4. Every new shell session on JURECA

```bash
jutil env activate -p training2625
source ~/.bashrc        # if uv / PATH additions aren't picked up
cd /p/scratch/training2625/<owner>/<team-folder>
```

Note: `$PROJECT` resolves to `/p/project1/training2625` (small/code storage)
— this is **not** the same filesystem as `/p/scratch/training2625` (large
scratch storage), which is where `Hackathon_Setup Finale.md` and the task
briefs expect datasets/team folders to live. Don't conflate the two paths.

## 5. Python environment (uv)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.local/bin/env
cat << 'EOF' >> ~/.bashrc
export UV_PYTHON_INSTALL_DIR=$PROJECT/$USER/uv/python
export UV_CACHE_DIR=$PROJECT/$USER/uv/cache
export UV_TOOL_DIR=$PROJECT/$USER/uv/tools
EOF
source ~/.bashrc
```
(`hackathon_setup.sh`/`teammate.sh` set up per-task `.venv`s automatically —
the above is only needed if you're building an environment by hand.)

## 6. Tasks ↔ HuggingFace datasets (verified via link extraction from the official PDFs)

| Task | Title | Dataset | Notes |
|---|---|---|---|
| task1 | Text Watermark Localization | https://huggingface.co/datasets/SprintML/watermark_localization | |
| task2 | Member vs Generated Inference (MGI) | https://huggingface.co/datasets/SprintML/MGI/ | RAR model weights: https://huggingface.co/yucornetto/RAR/blob/main/rar_xl.bin |
| task3 | FL Data Reconstruction from Gradients | https://huggingface.co/datasets/SprintML/FL_Data_Reconstruction | Official "task template" is a **Google Drive** link in the brief PDF (not HuggingFace) — see `task3/Task 3 Description.pdf` |

`hackathon_setup.sh` downloads all of these for you as part of Owner setup;
the table above is for manual/fallback access (e.g. `wget <url>` from inside
your task folder) or for an agent that needs to reason about what's where.

Read each task's `tldr.md` before writing any submission code — it has the
exact input/output schema and is already reconciled against the official
brief PDF in that folder.

## 7. Submission

All three tasks share **one leaderboard host** and **one team API key**:

- Leaderboard host: `http://35.192.205.84` (append `/leaderboard_page` to view standings)
- Team API key: see `cluster/team_config.sh` (`CISPA_API_KEY`) — issued
  per-team by Adam Dziedzic/Franziska Boenisch via e-mail on 2026-07-02.
  **Never fabricate or guess this value** — if a submission script needs one
  and `cluster/team_config.sh` doesn't have it, stop and ask the human.

Each task provides its own official `submission_template.py` (fetched via
`hackathon_setup.sh` or the task's HuggingFace/Drive link) — point it at the
API key from `cluster/team_config.sh` rather than hardcoding it a second time.
Per-task format, verified against the official brief PDFs:

| Task | Submission format | Cooldown |
|---|---|---|
| task1 (watermark localization) | `.jsonl`, one `{"document_id": ..., "scores": [...]}` per line, scores in `[0,1]`, length must equal that document's token count | none stated |
| task2 (MGI) | `.npz`, exactly 1800 images (IDs `0000`–`1799`, fixed direction ranges), each `256×256×3` | none stated |
| task3 (FL reconstruction) | `.pt` dict keyed `"model1"`.."model12"`, each a `(128,3,64,64)` float32 tensor in `[0,1]` | **5 min** normally, **2 min** if the last attempt errored — don't burn cooldowns on malformed files |

Full requirements (exact rejection rules, dataset field names, etc.) are in
each task's `tldr.md` and `Task N Description.pdf` — this table is a quick
reference, not the source of truth.

## 8. SLURM jobs

Template: `cluster/main.sh.template` (copy into a task folder, edit the `cd`
path, then `sbatch main.sh`). Matches the organizers' finals-specific
reservation from `Hackathon_Setup Finale.md`:

```bash
#SBATCH --account=training2625
#SBATCH --reservation=cispahack
#SBATCH --partition=dc-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
```

For quick interactive debugging without the reservation, `dc-gpu-devel` is
also available (confirmed via `sinfo`) — shorter queue, smaller allocation.

Useful commands:
```bash
sbatch main.sh                  # submit
squeue -u $USER                 # check status
scancel <jobid>                 # cancel
cat output/<jobid>.out          # stdout
nvidia-smi                      # on a compute node, once allocated
```

## 9. Agent checklist before touching any of this

1. `ssh -O check cispa` — if no master running, ask the human to log in first.
2. Wrap remote commands needing `jutil`/cluster tooling in `bash -lc '...'`.
3. Never invent the API key, dataset URLs, or task IDs — pull from this file
   or `cluster/team_config.sh`; ask the human if something's missing.
4. Confirm whether Owner setup has run (`ls /p/scratch/training2625/`) before
   assuming the shared team folder exists.
5. Read the target task's `tldr.md` before writing submission code — the
   competition's actual schema, not the paper's, is what gets scored.
