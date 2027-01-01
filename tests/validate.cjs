const fs = require("node:fs");
const gltf = require("gltf-validator");
if (process.argv.length < 3) throw Error("Expected GLB paths");
(async () => {
  for (const file of process.argv.slice(2)) {
    const raw = fs.readFileSync(file);
    const { issues: i } = await gltf.validateBytes(new Uint8Array(raw), {
      uri: file,
      maxIssues: 10000,
    });
    console.log(
      file,
      "errors",
      i.numErrors,
      "warnings",
      i.numWarnings,
      "info",
      i.numInfos,
      i.messages.slice(0, 2),
    );
    if (i.numErrors || i.numWarnings) process.exitCode = 1;
  }
})();
