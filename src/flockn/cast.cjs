// CPU-only triangle ray queries. One little-endian array job per anatomy patch / render.
// stdin: uint32 nFaces,nRays; float32 triangle XYZ & ray origin/direction.
// stdout: float32 [face or -1, baryB, baryC, depth] per ray. No engine or network.
"use strict";
const fs = require("node:fs");
function read(bytes) {
  const b = Buffer.allocUnsafeSlow(bytes);
  for (let offset = 0; offset < bytes;) {
    const n = fs.readSync(0, b, offset, bytes - offset, null);
    if (!n) {
      if (!offset) return null;
      throw Error("truncated request");
    }
    offset += n;
  }
  return b;
}
function run(f, r) {
  const n = f.length / 9,
    count = r.length / 6;
  const idx = new Int32Array(n);
  const a = new Float64Array(f.length),
    centers = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    idx[i] = i;
    for (let d = 0; d < 3; d++) {
      const j = 9 * i + d;
      a[j] = f[j];
      a[j + 3] = f[j + 3] - f[j];
      a[j + 6] = f[j + 6] - f[j];
      centers[i * 3 + d] = (f[j] + f[j + 3] + f[j + 6]) / 3;
    }
  }
  function branch(lo, hi) {
    let x = Infinity,
      y = x,
      z = x,
      X = -x,
      Y = X,
      Z = X;
    for (let b = lo; b < hi; b++) {
      for (let i = 9 * idx[b], k = i + 9; i < k; i += 3) {
        x = Math.min(x, f[i]);
        y = Math.min(y, f[i + 1]);
        z = Math.min(z, f[i + 2]);
        X = Math.max(X, f[i]);
        Y = Math.max(Y, f[i + 1]);
        Z = Math.max(Z, f[i + 2]);
      }
    }
    const node = {
      x: x - 0.00001,
      y: y - 0.00001,
      z: z - 0.00001,
      X: X + 0.00001,
      Y: Y + 0.00001,
      Z: Z + 0.00001,
      lo,
      hi,
      L: null,
      R: null,
    };
    if (hi - lo > 7) {
      const d = X - x >= Math.max(Y - y, Z - z) ? 0 : Y - y > Z - z ? 1 : 2,
        mid = (lo + hi) >> 1;
      idx
        .subarray(lo, hi)
        .sort((i, j) => centers[i * 3 + d] - centers[j * 3 + d]);
      node.L = branch(lo, mid);
      node.R = branch(mid, hi);
    }
    return node;
  }
  const root = branch(0, n),
    stack = new Array(80),
    out = new Float32Array(count * 4);
  for (let q = 0; q < count; q++) {
    const t = q * 6,
      ox = r[t],
      oy = r[t + 1],
      oz = r[t + 2],
      dx = r[t + 3] || 1e-18,
      dy = r[t + 4] || 1e-18,
      dz = r[t + 5] || 1e-18;
    const ix = 1 / dx,
      iy = 1 / dy,
      iz = 1 / dz;
    let best = 1e30,
      hit = -1,
      u = 0,
      v = 0,
      sp = 1;
    stack[0] = root;
    while (sp) {
      const b = stack[--sp];
      const mn = Math.max(
        0,
        ((dx > 0 ? b.x : b.X) - ox) * ix,
        ((dy > 0 ? b.y : b.Y) - oy) * iy,
        ((dz > 0 ? b.z : b.Z) - oz) * iz,
      );
      if (
        mn > best ||
        mn >
          Math.min(
            ((dx < 0 ? b.x : b.X) - ox) * ix,
            ((dy < 0 ? b.y : b.Y) - oy) * iy,
            ((dz < 0 ? b.z : b.Z) - oz) * iz,
          )
      )
        continue;
      if (b.L) {
        stack[sp++] = b.L;
        stack[sp++] = b.R;
        continue;
      }
      for (let e = b.lo; e < b.hi; e++) {
        const k = 9 * idx[e],
          ax = a[k + 3],
          ay = a[k + 4],
          az = a[k + 5],
          bx = a[k + 6],
          by = a[k + 7],
          bz = a[k + 8];
        const px = dy * bz - dz * by,
          py = dz * bx - dx * bz,
          pz = dx * by - dy * bx;
        const det = ax * px + ay * py + az * pz;
        if (Math.abs(det) < 1e-12) continue;
        const rx = ox - a[k],
          ry = oy - a[k + 1],
          rz = oz - a[k + 2];
        const U = (rx * px + ry * py + rz * pz) / det;
        if (U < -1e-7 || U > 1.0000001) continue;
        const sx = ry * az - rz * ay,
          sy = rz * ax - rx * az,
          sz = rx * ay - ry * ax;
        const V = (dx * sx + dy * sy + dz * sz) / det;
        if (V < -1e-7 || U + V > 1.0000001) continue;
        const dist = (bx * sx + by * sy + bz * sz) / det;
        if (dist >= 0 && dist < best) {
          best = dist;
          hit = idx[e];
          u = U;
          v = V;
        }
      }
    }
    out[q * 4] = hit;
    out[q * 4 + 1] = u;
    out[q * 4 + 2] = v;
    out[q * 4 + 3] = best;
  }
  const b = Buffer.from(out.buffer);
  for (let pos = 0; pos < b.length;)
    pos += fs.writeSync(1, b, pos, b.length - pos);
}
for (;;) {
  const head = read(8);
  if (!head) break;
  run(
    new Float32Array(read(head.readUInt32LE(0) * 36).buffer),
    new Float32Array(read(head.readUInt32LE(4) * 24).buffer),
  );
}
