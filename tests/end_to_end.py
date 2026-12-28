"""Runs keygen, search and combine in real pseudo-terminals. Usage: end_to_end.py BINARY RUN "SEARCH OPTIONS" [AGE]"""
import os, pty, re, stat, subprocess, sys, tempfile, time

binary, run, options = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3].split()
PASSPHRASE = "end to end test only"


def terminal(args, answers, cwd):
    """Returns exit code and everything shown on the terminal."""
    pid, fd = pty.fork()
    if pid == 0:
        os.chdir(cwd)
        os.execv(binary, [binary, *args])
    shown, answers = b"", list(answers)
    while True:
        try:
            chunk = os.read(fd, 4096)
        except OSError:
            break
        if not chunk:
            break
        shown += chunk
        if answers and shown.decode(errors="replace").count(answers[0][0]) >= 1:
            # rpassword prints the prompt just before it turns echo off; no person types that fast.
            time.sleep(0.2)
            os.write(fd, answers.pop(0)[1].encode() + b"\n")
    _, status = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(status), shown.decode(errors="replace")


with tempfile.TemporaryDirectory() as folder:
    code, shown = terminal(
        ["keygen"], [("recovered): ", PASSPHRASE), ("Repeat passphrase: ", PASSPHRASE)], folder
    )
    assert code == 0, shown
    assert PASSPHRASE not in shown, "passphrase echoed"
    public = re.search(r"\b0[23][0-9a-f]{64}\b", shown)[0]
    seed = os.path.join(folder, "seed.age")
    assert stat.S_IMODE(os.stat(seed).st_mode) == 0o600
    code, _ = terminal(["keygen"], [], folder)
    assert code != 0, "keygen must not overwrite a seed"

    result = subprocess.run(
        [binary, "search", "--public-key", public, "--run", run, *options],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    print(result.stderr.strip().splitlines()[-1])
    address = re.search(r"address: (T\w+)", result.stdout)[1]
    offset = re.search(r"offset:\s+([0-9a-f]{64})", result.stdout)[1]
    assert len(set(address[-int(run):])) == 1, address

    combine = ["combine", "--offset", offset, "--address", address]
    code, shown = terminal(
        combine, [("Seed passphrase: ", PASSPHRASE), ("clear the screen.", "")], folder
    )
    assert code == 0, shown
    key = re.search(r"Private key: ([0-9a-f]{64})", shown)[1]
    assert shown.index("\x1b[?1049h") < shown.index(key) < shown.index("\x1b[?1049l")
    assert key not in shown[shown.index("\x1b[?1049l"):], "key left on the normal screen"

    # Unrelated libraries must derive the same address from the final key.
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.stdout, saved = open(os.devnull, "w"), sys.stdout
    import generate_vectors
    sys.stdout = saved
    assert generate_vectors.address(int(key, 16)) == address

    code, shown = terminal(combine, [("Seed passphrase: ", "not the passphrase")], folder)
    assert code != 0 and "Private key" not in shown
    wrong = [*combine[:-1], address[:-1] + ("1" if address[-1] != "1" else "2")]
    code, shown = terminal(wrong, [("Seed passphrase: ", PASSPHRASE)], folder)
    assert code != 0 and "Private key: " not in shown and key not in shown
    piped = subprocess.run([binary, *combine], cwd=folder, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert piped.returncode != 0 and key not in piped.stdout + piped.stderr
    print(f"run of {run}: ok")

    if len(sys.argv) > 4:  # path of the reference age tool
        binary = sys.argv[4]
        code, shown = terminal(["-d", "seed.age"], [("passphrase", PASSPHRASE)], folder)
        assert code == 0, shown
        plain = re.search(r"\b[0-9a-f]{64}\b", re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", " ", shown))[0]
        assert (int(plain, 16) + int(offset, 16)) % generate_vectors.N == int(key, 16)
        print("reference age tool opens the seed file: ok")
