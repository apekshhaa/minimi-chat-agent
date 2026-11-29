// tsx uses process.geteuid() to name its temporary IPC directory. Some Node
// environments do not expose that POSIX API; provide a stable fallback without
// changing behavior on platforms that already implement it.
if (typeof process.geteuid !== "function") {
  Object.defineProperty(process, "geteuid", {
    configurable: true,
    value: () => process.env.USERNAME || process.env.USER || "local",
  });
}
