// Decode the pinned NTNU engineering GLB using the official meshoptimizer library.
const fs = require("node:fs");
const path = require("node:path");
const [file, outputDirectory, modulePath] = process.argv.slice(2);
const { MeshoptDecoder } = require(path.resolve(modulePath));

async function main() {
  const data = fs.readFileSync(file);
  const jsonLength = data.readUInt32LE(12);
  const gltf = JSON.parse(data.subarray(20, 20 + jsonLength).toString("utf8"));
  const binary = data.subarray(28 + jsonLength);
  await MeshoptDecoder.ready;
  fs.mkdirSync(outputDirectory, { recursive: true });
  for (const [i, view] of gltf.bufferViews.entries()) {
    const spec = view.extensions.EXT_meshopt_compression;
    const src = binary.subarray(spec.byteOffset, spec.byteOffset + spec.byteLength);
    const out = new Uint8Array(spec.count * spec.byteStride);
    MeshoptDecoder.decodeGltfBuffer(out, spec.count, spec.byteStride, src, spec.mode, spec.filter || "NONE");
    fs.writeFileSync(path.join(outputDirectory, "view-" + i + ".bin"), out);
  }
}
main().catch((error) => { console.error(error); process.exitCode = 1; });
