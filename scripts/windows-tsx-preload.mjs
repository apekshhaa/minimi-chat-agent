// tsx derives a temp directory from os.userInfo(). Some restricted Windows
// environments have no passwd record; this stable fallback keeps its CLI usable.
if (process.platform === "win32" && typeof process.geteuid !== "function") {
  Object.defineProperty(process, "geteuid", {
    configurable: true,
    value: () => process.env.USERNAME || "local",
  });
}
