"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const { EventEmitter } = require("node:events");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const { run, commands, SPEC } = require("../bin/metis.js");

function fakeSpawn(plan) {
  // also "signal:<NAME>"
  // plan: array of behaviours per call: "ok:<code>" or "enoent"
  const calls = [];
  const spawn = (cmd, argv, options) => {
    calls.push({ cmd, argv, options });
    const child = new EventEmitter();
    const step = plan[calls.length - 1];
    setImmediate(() => {
      if (step === "enoent") child.emit("error", Object.assign(new Error("not found"), { code: "ENOENT" }));
      else if (step.startsWith("signal:")) child.emit("close", null, step.split(":")[1]);
      else child.emit("close", Number(step.split(":")[1]), null);
    });
    return child;
  };
  return { spawn, calls };
}

function runWith(plan, args, proc) {
  return new Promise((resolve) => {
    const { spawn, calls } = fakeSpawn(plan);
    let err = "";
    run(args, {
      spawn,
      ...(proc ? { proc } : {}),
      stderr: { write: (s) => (err += s) },
      exit: (code) => resolve({ code, calls, err }),
    });
  });
}

const pkg = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "package.json"), "utf8"));

test("the spawned command pins thinkerwave-metis==0.1.0 exactly", async () => {
  assert.equal(SPEC, "thinkerwave-metis==0.1.0");
  const { calls } = await runWith(["ok:0"], ["check", "--k", "3"]);
  assert.equal(calls[0].cmd, "uvx");
  assert.deepEqual(calls[0].argv, ["--from", "thinkerwave-metis==0.1.0", "metis", "check", "--k", "3"]);
});

test("the pinned version equals the npm package version", () => {
  assert.equal(SPEC, `thinkerwave-metis==${pkg.version}`);
});

test("package.json has no install scripts", () => {
  const scripts = pkg.scripts || {};
  for (const name of ["preinstall", "install", "postinstall", "prepare", "prepublish", "prepublishOnly"]) {
    assert.equal(scripts[name], undefined, name);
  }
  assert.equal(pkg.name, "thinkerwave-metis");
  assert.equal(pkg.version, "0.1.0");
  assert.deepEqual(pkg.bin, { metis: "bin/metis.js" });
  assert.ok(Array.isArray(pkg.files) && pkg.files.length > 0);
});

test("no shell: arguments are passed as an argv array", async () => {
  const nasty = "x; rm -rf ~ $(whoami)";
  const { calls } = await runWith(["ok:0"], [nasty]);
  assert.equal(calls[0].options.shell, false);
  assert.equal(calls[0].argv[calls[0].argv.length - 1], nasty);
});

test("falls back to pipx when uvx is missing", async () => {
  const { calls, code } = await runWith(["enoent", "ok:0"], ["--version"]);
  assert.equal(calls.length, 2);
  assert.equal(calls[1].cmd, "pipx");
  assert.deepEqual(calls[1].argv, ["run", "--spec", "thinkerwave-metis==0.1.0", "metis", "--version"]);
  assert.equal(code, 0);
});

test("forwards stdio and the exit code", async () => {
  const { calls, code } = await runWith(["ok:3"], ["check"]);
  assert.equal(calls[0].options.stdio, "inherit");
  assert.equal(code, 3);
});

test("explains what to install when neither launcher exists", async () => {
  const { code, err, calls } = await runWith(["enoent", "enoent"], ["check"]);
  assert.equal(calls.length, 2);
  assert.equal(code, 127);
  assert.match(err, /uv .*or pipx/);
});

test("commands() lists uvx before pipx", () => {
  assert.deepEqual(commands([]).map((c) => c.cmd), ["uvx", "pipx"]);
});

test("a child killed by a signal exits 128 plus the signal number", async () => {
  const { code } = await runWith(["signal:SIGTERM"], ["check"]);
  assert.equal(code, 128 + os.constants.signals.SIGTERM);
  const r = await runWith(["signal:SIGINT"], ["check"]);
  assert.equal(r.code, 128 + os.constants.signals.SIGINT);
});

test("SIGINT and SIGTERM are forwarded to the child; exit-code mapping is kept", async () => {
  const handlers = {};
  const proc = { on: (sig, fn) => (handlers[sig] = fn) };
  const killed = [];
  const spawn = () => {
    const child = new EventEmitter();
    child.kill = (sig) => {
      killed.push(sig);
      setImmediate(() => child.emit("close", null, sig));
    };
    setImmediate(() => handlers.SIGTERM());
    return child;
  };
  const code = await new Promise((resolve) =>
    run(["check"], { spawn, proc, stderr: { write: () => {} }, exit: resolve })
  );
  assert.deepEqual(killed, ["SIGTERM"]);
  assert.equal(code, 128 + os.constants.signals.SIGTERM);
  assert.doesNotThrow(() => handlers.SIGINT());
  assert.deepEqual(killed, ["SIGTERM", "SIGINT"]);
});

test("a signal the child cannot take does not throw", () => {
  const handlers = {};
  const proc = { on: (sig, fn) => (handlers[sig] = fn) };
  run(["check"], { spawn: () => new EventEmitter(), proc, stderr: { write: () => {} }, exit: () => {} });
  assert.doesNotThrow(() => handlers.SIGINT());
});
