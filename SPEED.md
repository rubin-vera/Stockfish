# Stockfish speed trials on Linux

Use a dedicated clone. Keep the control checkout on speed-lab. The engine comes from official Stockfish master at initialization and stays pinned until a candidate passes.

    sudo apt-get update
    sudo apt-get install -y git build-essential python3-psutil curl unzip
    git clone -b speed-lab https://github.com/rubin-vera/Stockfish.git sf-speed
    cd sf-speed
    python3 speed.py init
    python3 speed.py status
    PYSHBENCH=.git/speed-lab/pyshbench python3 test_speed.py

Init accepts --runs 30 --jobs 8 --arch native. Use at least two physical cores and an idle VM. Check CPU topology with lscpu -e. Upstream pyshbench assumes adjacent SMT siblings and alternates CPU sets. The script checks the pyshbench Git blob before use.

## Try a patch

For a remote single commit directly on the printed baseline, fetch its branch and test FETCH_HEAD.

    git fetch origin trial-001
    python3 speed.py test FETCH_HEAD

For local edits use a separate worktree. Choose a fresh branch and directory for each trial.

    git worktree add -b trial-001 ../trial-001 speed-baseline
    # Edit the engine in ../trial-001, then commit the intended files
    git -C ../trial-001 add src
    git -C ../trial-001 commit -m "Describe the change"
    python3 speed.py test trial-001
    python3 speed.py status

Only test trusted commits. Builds execute the candidate Makefile. Each trial rebuilds both revisions with GCC make build and checks default bench node counts against the initial signature. A matching count is a sanity check, not proof of identical play. The runner locks this clone during testing. Keep speed-baseline reserved for the runner.

The first gain must exceed 0.5%. Subsequent gains must reach 1%, 1.5%, 2% and so on against the current baseline. Rejections leave the gate unchanged. The decision uses the ratio of summed test NPS to summed base NPS, without a significance filter. VM noise can cause false positives. Inspect the paired samples and reported probability in .git/speed-lab/<timestamp>-<sha>/bench.log. Completed trials also have result.json. A failed subprocess exits with an error. Both normal outcomes exit successfully.

Accepted commits advance the local speed-baseline branch. Nothing is pushed automatically. To share accepted commits with GitHub before discarding a VM, run git push origin speed-baseline. Preserve .git/speed-lab separately for configuration and measurements. Do not reinitialize between trials.
