// Clean 3D seated breathing mirror (zero 2D X-ray cutout, persistent plate cache, offscreen mat).
// Breath amplitude comes from the guide clock, never inferred from the camera.
export function shoulderTilt(a, b) {
  const [left, right] = a[0] < b[0] ? [a, b] : [b, a];
  return Math.atan2(right[1] - left[1], right[0] - left[0]);
}

const STUDIO_BG = "#e8eceb";
const matCache = new Map();
const matPadPath = "M-200 -40 L200 -40 Q210 -40 217 -34 L271 17 Q280 26 254 26 H-254 Q-280 26 -271 17 L-217 -34 Q-210 -40 -200 -40Z";

function getMatCanvas(side) {
  const key = side ? "side" : "front";
  if (matCache.has(key)) return matCache.get(key);
  const off = document.createElement("canvas");
  off.width = 640;
  off.height = 140;
  const c = off.getContext("2d");
  c.translate(320, 74);

  function shadow(x, y, w, h, color) {
    c.save();
    c.translate(x, y);
    c.scale(w, h);
    const g = c.createRadialGradient(0, 0, 0, 0, 0, 1);
    g.addColorStop(0, color);
    g.addColorStop(1, "rgba(15, 54, 64, 0)");
    c.fillStyle = g;
    c.fillRect(-1, -1, 2, 2);
    c.restore();
  }

  shadow(0, 12, 295, 42, "rgba(15, 54, 64, 0.16)");
  const fabric = c.createLinearGradient(0, -30, 0, 29);
  fabric.addColorStop(0, "#cfd8d7");
  fabric.addColorStop(1, "#aebcbb");
  const pad = new Path2D(matPadPath);
  c.save();
  c.translate(0, 4);
  c.fillStyle = "#8fa1a1";
  c.fill(pad);
  c.restore();
  c.fillStyle = fabric;
  c.fill(pad);
  c.strokeStyle = "rgba(15, 54, 64, 0.14)";
  c.lineWidth = 1;
  c.stroke(pad);

  if (side) {
    shadow(0, -5, 198, 25, "rgba(15, 54, 64, 0.22)");
    shadow(-56, -2, 82, 11, "rgba(15, 54, 64, 0.28)");
    shadow(88, -2, 54, 11, "rgba(15, 54, 64, 0.26)");
  } else {
    shadow(0, -14, 200, 38, "rgba(15, 54, 64, 0.22)");
    shadow(0, -3, 150, 14, "rgba(15, 54, 64, 0.28)");
    shadow(-90, -10, 68, 15, "rgba(15, 54, 64, 0.22)");
  }
  matCache.set(key, off);
  return off;
}

function drawSeated(ctx, air, tilt, side, low, high, mix) {
  ctx.fillStyle = STUDIO_BG;
  ctx.fillRect(0, 0, 640, 480);
  ctx.drawImage(getMatCanvas(side), 0, 336);

  ctx.save();
  // Mirror subtle shoulder slope without rotating the seated contact base.
  if (tilt) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 294, 640, 186);
    ctx.clip();
    ctx.drawImage(low, 0, 0, 640, 480);
    ctx.restore();
    ctx.beginPath();
    ctx.rect(0, 0, 640, 295);
    ctx.clip();
    ctx.transform(1, tilt, 0, 1, 0, -320 * tilt);
  }
  ctx.drawImage(low, 0, 0, 640, 480);
  if (high && high !== low && mix > 0) {
    ctx.globalAlpha = mix;
    ctx.drawImage(high, 0, 0, 640, 480);
    ctx.globalAlpha = 1;
  }

  // Single lightweight diaphragmatic warmth pulse over belly/lower ribs (zero X-ray ribs/lungs).
  if (air > 0.01) {
    const cx = side ? 294 : 320;
    const cy = side ? 236 : 230;
    const rx = side ? 28 : 50;
    const ry = side ? 36 : 40;
    ctx.save();
    ctx.translate(cx, cy);
    ctx.scale(rx, ry);
    const glow = ctx.createRadialGradient(0, 0, 0, 0, 0, 1);
    glow.addColorStop(0, `rgba(218, 92, 74, ${(0.24 * air).toFixed(3)})`);
    glow.addColorStop(0.6, `rgba(218, 92, 74, ${(0.10 * air).toFixed(3)})`);
    glow.addColorStop(1, "rgba(218, 92, 74, 0)");
    ctx.fillStyle = glow;
    ctx.fillRect(-1, -1, 2, 2);
    ctx.restore();
  }
  ctx.restore();
}

export function createMirror(canvas, mode, reduced, initialPlate) {
  const ctx = canvas.getContext("2d");
  let current, target, frame, expiry, last = 0, previous;
  let activeView = "";
  // Retain all 5 decoded WebP plates for the active view (eliminates decode stutter).
  const figures = new Map();
  if (initialPlate?.naturalWidth) {
    const initKey = canvas.dataset.view || "front";
    figures.set(initKey, initialPlate);
    activeView = initKey;
  }

  function plate(side, level = 0) {
    const name = (side ? "side" : "front") + (level ? "-" + level : "");
    if (!figures.has(name)) {
      const image = new Image();
      image.decoding = "async";
      figures.set(name, image);
      image.onload = () => {
        if (!target || figures.get(name) !== image) return;
        previous = null;
        preview(true);
      };
      image.src = new URL("./assets/atlas_m9/breath-" + name + ".webp?v=20261222_m96", import.meta.url);
    }
    const image = figures.get(name);
    return image.naturalWidth ? image : null;
  }

  function preloadView(side) {
    const key = side ? "side" : "front";
    if (activeView && activeView !== key) {
      for (const [name, img] of figures) {
        if (!name.startsWith(key)) {
          img.onload = null;
          figures.delete(name);
        }
      }
    }
    activeView = key;
    for (let lvl = 0; lvl <= 4; lvl++) plate(side, lvl);
  }

  function draw(now) {
    const began = performance.now();
    if (!target || document.hidden) {
      frame = 0;
      return;
    }
    const mix = reduced.matches ? 1 : 1 - Math.exp(-(now - last) / 80);
    last = now;

    let moving = false;
    for (const i of [1, 2]) {
      for (const k of [0, 1]) {
        const delta = target[i][k] - current[i][k];
        if (Math.abs(delta) > 0.45) moving = true;
        current[i][k] += delta * mix;
      }
    }

    const [, a, b] = current;
    const tilt = Math.max(-0.28, Math.min(0.28, shoulderTilt(a, b)));

    const dialog = canvas.closest("dialog");
    const rawAir = parseFloat(canvas.style.getPropertyValue("--air") || dialog?.style.getPropertyValue("--air")) || 0;
    const air = Math.max(0, Math.min(1, rawAir));
    const profile = canvas.dataset.view === "side";
    if (!moving && previous && previous.air === air && previous.tilt === tilt && previous.profile === profile) {
      frame = 0;
      return;
    }

    preloadView(profile);
    const art = plate(profile, 0);
    if (!art) {
      frame = 0;
      return;
    }

    const index = air * 4;
    const lo = Math.floor(index);
    const hi = Math.ceil(index);
    const low = plate(profile, lo) || art;
    const high = hi !== lo ? (plate(profile, hi) || low) : low;

    previous = { air, tilt, profile };
    const scale = canvas.width / 640;
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    drawSeated(ctx, air, tilt * 0.28, profile, low, high, index - lo);
    canvas.dataset.renderMs = (performance.now() - began).toFixed(3);
    canvas.dataset.frames = String((+canvas.dataset.frames || 0) + 1);
    frame = !reduced.matches && moving ? requestAnimationFrame(draw) : 0;
  }

  function preview(immediate = false, paced = false) {
    if (paced && previous && performance.now() - last < 1000 / 30 - 1) return;
    if (!target) {
      current = target = [[320, 0], [194, 150], [446, 150]];
      mode.textContent = "Minh họa";
      canvas.width = canvas.id === "roomRig" ? 960 : 800;
      canvas.height = (canvas.width * 3) / 4;
      canvas.hidden = false;
    }
    if (immediate) {
      cancelAnimationFrame(frame);
      draw(performance.now());
    } else if (!frame) {
      frame = requestAnimationFrame(draw);
    }
  }

  function reset() {
    clearTimeout(expiry);
    cancelAnimationFrame(frame);
    previous = current = target = null;
    activeView = "";
    delete canvas.dataset.frames;
    delete canvas.dataset.renderMs;
    for (const image of figures.values()) image.onload = null;
    figures.clear();
    frame = 0;
    canvas.hidden = true;
    canvas.width = canvas.height = 1;
    mode.textContent = "Minh họa";
  }

  function releaseTilt() {
    clearTimeout(expiry);
    if (!current) preview();
    mode.textContent = "Minh họa";
    target = [[320, 0], [194, 150], [446, 150]];
    preview();
  }

  function update(rig) {
    if (!rig) {
      releaseTilt();
      return;
    }
    clearTimeout(expiry);
    expiry = setTimeout(releaseTilt, 900);
    const pts = rig.map((p) => p && [640 * p[0], 480 * p[1]]);
    if (!pts[1] || !pts[2]) {
      releaseTilt();
      return;
    }
    if (!current) preview();
    target = pts;
    if (current?.length !== pts.length) current = pts;
    canvas.hidden = false;
    mode.textContent = "Theo chuyển động vai";
    if (!frame) frame = requestAnimationFrame(draw);
  }

  return { reset, update, preview, currentPlate: () => figures.get(canvas.dataset.view || "front") };
}
