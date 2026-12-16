# Keep jobs running after SSH (tmux)

Run long jobs inside tmux on Wish so closing SSH does not kill them.

```bash
# New session
tmux new -s gppi04

# List sessions
tmux ls

# Attach
tmux attach -t gppi04

# Detach (jobs keep running): Ctrl+b, then d

# Rename session
tmux rename-session -t gppi04 gppi07
# Or from inside the session: Ctrl+b, then $

# Kill session
tmux kill-session -t gppi04
```
