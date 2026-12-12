import * as THREE from 'three';
const ray = new THREE.Raycaster(), ndc = new THREE.Vector2(), fwd = new THREE.Vector3(), d = new THREE.Vector3();
export function stopGlide(c) {
  if (c._sphericalDelta) c._sphericalDelta.set(0, 0, 0);
  if (c._panOffset) c._panOffset.set(0, 0, 0);
  if ('_scale' in c) c._scale = 1;
}
function depthAt(camera, el, scene, x, y, info = {}) {
  const r = el.getBoundingClientRect(); if (!r.width || !r.height) return null;
  ndc.set(((x - r.left) / r.width) * 2 - 1, -((y - r.top) / r.height) * 2 + 1);
  scene.updateMatrixWorld(); camera.updateMatrixWorld();
  ray.setFromCamera(ndc, camera);
  const meshes = [];
  scene.traverseVisible((o) => {
    const m = o.material;
    if (!o.isMesh || !m || Array.isArray(m) || m.visible === false || m.colorWrite === false || (m.transparent && m.opacity < 0.5)) return;
    if (!o.frustumCulled) o.geometry.computeBoundingSphere();
    meshes.push(o);
  });
  const hit = ray.intersectObjects(meshes, false)[0];
  info.scenery = !!(hit && hit.object.userData.scenery);
  if (!hit || info.scenery) return null;
  fwd.set(0, 0, -1).transformDirection(camera.matrixWorld);
  return d.copy(hit.point).sub(camera.position).dot(fwd);
}
export function grabPan(c, scene, target = () => c.target) {
  const el = c.domElement, cam = c.object, touches = new Map();
  let panning = false, damping = c.enableDamping;
  const begin = (x, y) => {
    if (!c.enabled || !c.enablePan) return;
    const t0 = performance.now(), info = {}, z = depthAt(cam, el, scene(), x, y, info), zt = cam.position.distanceTo(target());
    c.panSpeed = z > 1e-6 && zt > 1e-6 ? THREE.MathUtils.clamp(z / zt, 0.02, 50) : 1;
    c.grabInfo = { ratio: +c.panSpeed.toFixed(4), hit: z !== null, scenery: info.scenery, ms: +(performance.now() - t0).toFixed(1) };
    if (!panning) { damping = c.enableDamping; panning = true; }
    stopGlide(c); c.enableDamping = false;
  };
  el.addEventListener('pointerdown', (e) => {
    if (e.pointerType === 'touch') {
      touches.set(e.pointerId, [e.clientX, e.clientY]);
      if (touches.size === 2) { const [a, b] = [...touches.values()]; begin((a[0] + b[0]) / 2, (a[1] + b[1]) / 2); }
    } else {
      const mod = e.shiftKey || e.ctrlKey || e.metaKey;
      if ((e.button === 2 && !mod) || (e.button === 0 && mod)) begin(e.clientX, e.clientY);
    }
  }, true);
  const lift = (e) => touches.delete(e.pointerId);
  el.addEventListener('pointerup', lift, true);
  el.addEventListener('pointercancel', lift, true);
  let swallowUntil = 0;
  window.addEventListener('contextmenu', (e) => { if (performance.now() < swallowUntil) e.preventDefault(); }, true);
  c.addEventListener('end', () => {
    if (!panning) return;
    panning = false; c.enableDamping = damping; c.panSpeed = 1;
    swallowUntil = performance.now() + 500;
  });
}
