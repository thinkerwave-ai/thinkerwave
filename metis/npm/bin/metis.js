#!/usr/bin/env node
"use strict";
// Launcher for the Python `metis` CLI. No shell is involved: the command and its arguments are passed
// to spawn as an argv array, so nothing the user types is interpreted by a shell.
const { spawn: realSpawn } = require("node:child_process");
const os = require("node:os");

const PY_PACKAGE = "thinkerwave-metis";
const PY_VERSION = "0.1.0"; // keep equal to this package's version and to the PyPI release
const SPEC = `${PY_PACKAGE}==${PY_VERSION}`;

function commands(args) {
  return [
    { cmd: "uvx", argv: ["--from", SPEC, "metis", ...args] },
    { cmd: "pipx", argv: ["run", "--spec", SPEC, "metis", ...args] },
  ];
}

// Try each launcher in turn; fall through only when the program is not installed (ENOENT).
function run(args, { spawn = realSpawn, stderr = process.stderr, exit = process.exit, proc = process } = {}) {
  // SIGINT and SIGTERM sent to this launcher (for example by a CI runner or a process manager, which signal
  // only the parent) are forwarded to the child. The parent stays alive to report the child's real exit
  // status instead of dying first.
  let child = null;
  const forward = (sig) => () => {
    if (child && typeof child.kill === "function") {
      try {
        child.kill(sig);
      } catch (_) {
        // the child has already exited
      }
    }
  };
  proc.on("SIGINT", forward("SIGINT"));
  proc.on("SIGTERM", forward("SIGTERM"));
  const options = commands(args);
  const attempt = (i) => {
    const { cmd, argv } = options[i];
    child = spawn(cmd, argv, { stdio: "inherit", shell: false });
    child.on("error", (err) => {
      if (err && err.code === "ENOENT" && i + 1 < options.length) return attempt(i + 1);
      if (err && err.code === "ENOENT") {
        stderr.write(
          "metis: needs uv (https://docs.astral.sh/uv/) or pipx (https://pipx.pypa.io/, which needs Python) on your PATH.\n" +
            `Or install directly: pip install ${SPEC}\n`
        );
      } else {
        stderr.write(`metis: could not start ${cmd}: ${err && err.message}\n`);
      }
      exit(127);
    });
    child.on("close", (code, signal) => {
      exit(signal ? 128 + (os.constants.signals[signal] || 0) : code === null ? 1 : code);
    });
  };
  attempt(0);
}

module.exports = { run, commands, SPEC };

if (require.main === module) run(process.argv.slice(2));
