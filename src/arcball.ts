// ── Arcball Controls ──────────────────────────────────────────────────────────
// Reference: http://courses.cms.caltech.edu/cs171/assignments/hw3/hw3-notes/notes-hw3.html
//
// screenToSphere: maps a canvas pixel to a point on the unit sphere (or z=0
// if outside), following the Caltech notes exactly.
//
// Camera orbit (no selection):
//   dq is computed in view/NDC space and pre-multiplied onto camQuat.
//
// Object rotation (object selected):
//   The arcball axis is in NDC/view space.  We convert it to world space by
//   rotating with the *inverse* of the camera quaternion, then apply the
//   world-space delta rotation to the object's own quaternion.
//   This makes the object rotate "in place" around its own center, with axes
//   that always follow the screen – exactly like dragging the sphere surface.

import { quat, vec3, type Vec3, type Vec4 } from './math';
import type { Renderer } from './renderer';

// Map canvas pixel → sphere point in NDC.
// x ∈ [-1,1] left→right,  y ∈ [-1,1] bottom→top,  z ≥ 0.
// No normalization – z=0 outside the sphere gives a pure z-axis spin.
function screenToSphere(px: number, py: number, w: number, h: number): Vec3 {
  const x =  2.0 * px / w - 1.0;
  const y = -2.0 * py / h + 1.0;
  const r2 = x * x + y * y;
  const z = r2 <= 1.0 ? Math.sqrt(1.0 - r2) : 0.0;
  return [x, y, z];
}

// Smallest rotation quaternion that takes unit-vector `from` to `to`.
// Uses arccos(clamp(dot,−1,1)) to avoid NaN at parallel/anti-parallel vectors.
function rotationBetween(from: Vec3, to: Vec3): Vec4 {
  const a = vec3.normalize(from);
  const b = vec3.normalize(to);
  const d = Math.min(1.0, Math.max(-1.0, vec3.dot(a, b)));
  const angle = Math.acos(d);
  if (angle < 1e-7) return quat.identity();
  const axisRaw = vec3.cross(a, b);
  if (vec3.length(axisRaw) < 1e-9) return quat.identity();
  return quat.fromAxisAngle(vec3.normalize(axisRaw), angle);
}

// Rotate a Vec3 by a unit quaternion:  v' = q * [v,0] * q⁻¹
function rotateVec3ByQuat(v: Vec3, q: Vec4): Vec3 {
  const [qx, qy, qz, qw] = q;
  // t = 2 * (q.xyz × v)
  const tx = 2 * (qy * v[2] - qz * v[1]);
  const ty = 2 * (qz * v[0] - qx * v[2]);
  const tz = 2 * (qx * v[1] - qy * v[0]);
  return [
    v[0] + qw * tx + qy * tz - qz * ty,
    v[1] + qw * ty + qz * tx - qx * tz,
    v[2] + qw * tz + qx * ty - qy * tx,
  ];
}

export class ArcballControls {
  renderer: Renderer;
  canvas: HTMLCanvasElement;
  isDragging = false;
  startV: Vec3 = [0, 0, 1];
  private lastTouchId = -1;

  constructor(renderer: Renderer) {
    this.renderer = renderer;
    this.canvas = renderer.canvas;
    this.attach();
  }

  attach() {
    this.canvas.addEventListener('mousedown',    this.onMouseDown);
    this.canvas.addEventListener('mousemove',    this.onMouseMove);
    window  .addEventListener('mouseup',         this.onMouseUp);
    this.canvas.addEventListener('wheel',        this.onWheel, { passive: false });
    this.canvas.addEventListener('contextmenu',  e => e.preventDefault());
    this.canvas.addEventListener('touchstart',   this.onTouchStart, { passive: false });
    this.canvas.addEventListener('touchmove',    this.onTouchMove,  { passive: false });
    this.canvas.addEventListener('touchend',     this.onTouchEnd);
  }

  private pt(clientX: number, clientY: number) {
    const r = this.canvas.getBoundingClientRect();
    return screenToSphere(clientX - r.left, clientY - r.top, r.width, r.height);
  }

  onMouseDown = (e: MouseEvent) => {
    this.isDragging = true;
    this.startV = this.pt(e.clientX, e.clientY);
  };

  onMouseMove = (e: MouseEvent) => {
    if (!this.isDragging) return;
    const cur = this.pt(e.clientX, e.clientY);
    this.apply(this.startV, cur);
    this.startV = cur;   // incremental: each step is a tiny rotation
  };

  onMouseUp = () => { this.isDragging = false; };

  onTouchStart = (e: TouchEvent) => {
    e.preventDefault();
    if (e.touches.length !== 1) return;
    const t = e.touches[0];
    this.lastTouchId = t.identifier;
    this.isDragging = true;
    this.startV = this.pt(t.clientX, t.clientY);
  };

  onTouchMove = (e: TouchEvent) => {
    e.preventDefault();
    if (!this.isDragging) return;
    const t = Array.from(e.touches).find(tt => tt.identifier === this.lastTouchId);
    if (!t) return;
    const cur = this.pt(t.clientX, t.clientY);
    this.apply(this.startV, cur);
    this.startV = cur;
  };

  onTouchEnd = () => { this.isDragging = false; };

  // ── Core: apply one incremental arcball step ─────────────────────────────
  private apply(from: Vec3, to: Vec3) {
    const r   = this.renderer;
    // dq is the rotation in NDC/view space (screen space)
    const dq  = rotationBetween(from, to);

    if (r.selected) {
      // ── Object rotation ────────────────────────────────────────────────
      // The arcball axis is in view space.  Convert to world space:
      //   camQuat   = view-from-world  (world → view)
      //   camQuat⁻¹ = world-from-view  (view  → world)
      //
      // conjugate of a unit quat = its inverse
      // camQuat encodes camera orientation in world space (camera→world).
      // The arcball axis is in NDC/view space. To express it in world space
      // we conjugate dq with camQuat:
      //   dq_world = camQuat ∘ dq ∘ camQuat⁻¹
      // (sandwich product: rotate dq's axis from view→world)
      const [cx, cy, cz, cw] = r.camQuat;
      const camInv: Vec4 = [-cx, -cy, -cz, cw]; // conjugate = inverse for unit quat
      const dqWorld = quat.normalize(
        quat.multiply(quat.multiply(r.camQuat, dq), camInv)
      );

      const obj = r.selected;

      // Rotate around the object's own center in world space, not around the
      // world origin. The mesh center (in object/local space) must stay fixed.
      //
      // World-space center before rotation:
      //   C = translate + R_old * meshCenter
      // After applying dqWorld to rotation:
      //   C' = translate' + dqWorld * R_old * meshCenter
      // To keep C' == C:
      //   translate' = C - dqWorld * R_old * meshCenter
      //              = translate + R_old * meshCenter - dqWorld * R_old * meshCenter

      // mesh.center is in local space; apply scale to get scaled local center
      const mc = obj.mesh.center;
      const meshCenter: Vec3 = [
        mc[0] * obj.scaleV[0],
        mc[1] * obj.scaleV[1],
        mc[2] * obj.scaleV[2],
      ];

      // Rotate mesh center by the OLD rotation quaternion → world-space offset
      const oldRotatedCenter = rotateVec3ByQuat(meshCenter, obj.rotation);

      // Apply delta rotation
      const newRotation = quat.normalize(quat.multiply(dqWorld, obj.rotation));

      // Rotate mesh center by the NEW rotation quaternion
      const newRotatedCenter = rotateVec3ByQuat(meshCenter, newRotation);

      // Adjust translation so the world-space center stays fixed
      obj.translate = [
        obj.translate[0] + oldRotatedCenter[0] - newRotatedCenter[0],
        obj.translate[1] + oldRotatedCenter[1] - newRotatedCenter[1],
        obj.translate[2] + oldRotatedCenter[2] - newRotatedCenter[2],
      ];

      obj.rotation = newRotation;
    } else {
      // ── Camera orbit ───────────────────────────────────────────────────
      // Pre-multiply keeps the arcball "natural": dragging right always
      // rotates rightward regardless of accumulated orientation.
      r.camQuat = quat.normalize(quat.multiply(dq, r.camQuat));
    }
  }

  onWheel = (e: WheelEvent) => {
    e.preventDefault();
    const f = e.deltaY > 0 ? 1.1 : 0.9;
    this.renderer.camDistance = Math.max(0.1, Math.min(2000, this.renderer.camDistance * f));
  };
}
