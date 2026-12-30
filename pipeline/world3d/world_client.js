// Page-context bridge for world3d.  Configured before game scripts run:
//   window.__WB3D = {url:'http://127.0.0.1:PORT/world', key:'...', apply:false}
// Binary WebSocket frames of /game.php are batched to the loopback service.
(function () {
  const cfg = window.__WB3D;
  if (!cfg || !cfg.url || !cfg.key) return;
  if (window.__WB3DClient) return;
  const Native = window.WebSocket;
  if (typeof Native !== 'function') return;
  const base = String(cfg.url).replace(/\/$/, '');
  const maxPlanAgeMs = Number.isFinite(cfg.maxPlanAgeMs) ? cfg.maxPlanAgeMs : 400;
  const holdLeaseMs = Number.isFinite(cfg.holdLeaseMs) ? cfg.holdLeaseMs : 450;
  const MAX_BATCH_FRAMES = 128;
  const MAX_BATCH_BYTES = 700000;
  const MAX_QUEUE_FRAMES = 4096;
  const MAX_QUEUE_BYTES = 2000000;
  const MAX_FRAME_BYTES = 65536;
  const stats = {
    framesIn: 0, framesOut: 0, skipped: 0, batches: 0, errors: 0,
    plans: 0, applied: 0, lastError: '', lastPlanAt: 0,
    skippedLock: 0, skippedHidden: 0, mouseEvents: 0, keyEvents: 0, jumpEvents: [],
    lockChanges: 0, clamped: 0, lastSeq: 0, pollErrors: 0, pollPlans: 0,
    pushedPlans: 0, pushErrors: 0, controlByAction: {},
    stale: 0, leaseReleases: 0, fireEvents: 0, cooldownSkips: 0, weaponEvents: [], polls: 0, recent: [],
    autoStarts: 0, autoRenewals: 0, autoContinued: 0, autoTimeouts: 0, longHolds: 0,
    seen: {}, streamResets: 0, batchMsTotal: 0, batchMsMax: 0,
    pollMsTotal: 0, pollMsMax: 0, respawns: 0, respawnsUnlocked: 0,
  };
  // Anchor the counter to the document so a reset on an older page cannot
  // claim a new timestamp after a reload.
  const originEpoch = Math.trunc(performance.timeOrigin * 1000);
  const pageEpoch = Number.isSafeInteger(originEpoch) ? originEpoch : 0;
  const streamKey = 'WB3DStreamEpoch:' + base;
  let lastConnection = 0;
  let active = null;
  let queue = [];
  let queueBytes = 0;
  let timer = null;
  let lastPlan = null;
  let lastSeq = 0;
  let keyTarget = null;
  let mouseTarget = null;
  let mouseTargetR = null;
  const manualAssist = cfg.manualAssist === true;
  const physical = new Set();
  let assistSince = Infinity;
  let assistBadge = null;
  let inChat = false;

  function assistReady() {
    const c = canvas();
    return !!active && !!c && document.pointerLockElement === c && !document.hidden &&
      (!document.hasFocus || document.hasFocus()) && !inChat;
  }

  function showAssist(hint = '') {
    if (!manualAssist || !document.body || !canvas()) return;
    if (!assistBadge?.isConnected) {
      assistBadge = document.createElement('div');
      assistBadge.id = 'wb-assist-mode';
      assistBadge.style.cssText = 'position:fixed;top:12px;left:24%;z-index:2147483647;' +
        'padding:6px 11px;border-radius:6px;pointer-events:none;user-select:none;' +
        'font:600 14px/18px sans-serif;background:rgba(12,18,24,.84)';
      document.body.appendChild(assistBadge);
    }
    const text = 'C · Автоогонь ' + (stats.assistEnabled ? 'ВКЛ' : 'ВЫКЛ') +
      (stats.assistEnabled && hint ? ' · ' + hint : '');
    if (assistBadge.textContent === text) return;
    assistBadge.textContent = text;
    assistBadge.style.color = stats.assistEnabled ? '#79ffb0' : '#f3f5ff';
  }

  const assistHints = {
    __proto__: null,
    no_confirmed_target: 'Нет доступной цели', obstructed: 'Линия огня перекрыта',
    no_intercept: 'Вне досягаемости', empty: 'Нажмите R', reloading: 'Перезарядка',
    reload_wait: 'Нажмите R', weapon_wait: 'Ожидание оружия', slot_raise: 'Смена оружия',
    ads_open: 'Открытие прицела', await_server: 'Ожидание сервера',
    sniper_frame: 'Задержка дыхания',
    sniper_settle: 'Остановитесь для выстрела', sniper_brake: 'Стабилизация прицела',
  };

  function setAssist(enabled) {
    if (!manualAssist) return;
    stats.assistEnabled = enabled;
    assistSince = enabled ? performance.now() : Infinity;
    releaseInputs();
    showAssist();
  }

  function loseControl() {
    if (!manualAssist) return;
    inChat = false;
    setAssist(false);
    physical.clear();
  }

  function pauseAssist(ms) {
    if (!stats.assistEnabled) return;
    releaseInputs();
    assistSince = Math.max(assistSince, performance.now() + ms);
  }

  function canAssist(at) {
    return stats.assistEnabled && at >= assistSince && !physical.has(0) && assistReady();
  }

  function b64(u8) {
    let s = '';
    const chunk = 0x8000;
    for (let i = 0; i < u8.length; i += chunk) {
      s += String.fromCharCode.apply(null, u8.subarray(i, i + chunk));
    }
    return btoa(s);
  }

  function canvas() {
    return document.querySelector('canvas#unity-canvas');
  }

  function dispatchMouse(target, type, dx, dy, buttons, button = 0) {
    if (!target) return;
    let r = {left: 0, top: 0, width: 1276, height: 720};
    try {
      const box = target.getBoundingClientRect();
      if (box && Number.isFinite(box.left)) r = box;
    } catch (e) {}
    target.dispatchEvent(new MouseEvent(type, {
      bubbles: true, cancelable: true, view: window, button, buttons,
      movementX: dx || 0, movementY: dy || 0, shiftKey: held.has('ShiftLeft'),
      clientX: r.left + r.width / 2, clientY: r.top + r.height / 2,
    }));
  }

  function mouse(type, dx, dy, button = 0) {
    const c = canvas();
    // A real press owns that button until the user's own mouseup.
    if (type !== 'mousemove' && physical.has(button)) return;
    const buttons = (fireDown || physical.has(0) ? 1 : 0) | (adsDown || physical.has(2) ? 2 : 0);
    if (type === 'mousedown' && c) {
      if (button === 2) mouseTargetR = c;
      else mouseTarget = c;
    }
    if (type === 'mouseup') {
      // Each button releases on the current canvas and its own down target.
      const downTarget = button === 2 ? mouseTargetR : mouseTarget;
      const targets = [];
      if (c) targets.push(c);
      if (downTarget && downTarget !== c) targets.push(downTarget);
      if (!c && targets[targets.length - 1] !== document) targets.push(document);
      for (const t of targets) dispatchMouse(t, type, dx, dy, buttons, button);
      return;
    }
    const target = c || mouseTarget || mouseTargetR;
    if (target) dispatchMouse(target, type, dx, dy, buttons, button);
  }

  function dispatchKey(target, code, down, key, num) {
    if (!target) return;
    target.dispatchEvent(new KeyboardEvent(down ? 'keydown' : 'keyup', {
      bubbles: true, cancelable: true, view: window, key, code,
      keyCode: num, which: num, shiftKey: code === 'ShiftLeft' ? down : held.has('ShiftLeft'),
      location: code === 'ShiftLeft' ? 1 : 0,
    }));
  }

  const keyCodes = {
    __proto__: null,
    KeyW: ['w', 87], KeyA: ['a', 65], KeyS: ['s', 83], KeyD: ['d', 68],
    Space: [' ', 32], KeyR: ['r', 82], Enter: ['Enter', 13], Escape: ['Escape', 27],
    Digit1: ['1', 49], Digit2: ['2', 50], Digit3: ['3', 51], Digit4: ['4', 52],
    Digit5: ['5', 53], Digit6: ['6', 54], Digit7: ['7', 55], Key4: ['4', 52],
    ShiftLeft: ['Shift', 16], ShiftRight: ['Shift', 16], ControlLeft: ['Control', 17],
    KeyC: ['c', 67], KeyG: ['g', 71], KeyF: ['f', 70], KeyQ: ['q', 81],
    KeyE: ['e', 69], KeyV: ['v', 86], KeyH: ['h', 72], KeyT: ['t', 84],
    Tab: ['Tab', 9], KeyM: ['m', 77], KeyX: ['x', 88], KeyB: ['b', 66],
  };

  function normalizeKey(code) {
    if (code === ' ') return 'Space';
    if (code.length !== 1) return code;
    if (/[a-z]/i.test(code)) return 'Key' + code.toUpperCase();
    if (/[0-9]/.test(code)) return 'Digit' + code;
    return code;
  }

  let lastMovementAt = null;
  let breathAt = null;
  function keyEvent(code, down) {
    if (code === 'ShiftLeft' && (physical.has('ShiftLeft') || physical.has('ShiftRight'))) {
      if (!down) breathAt = null;
      else if (breathAt === null) breathAt = performance.now();
      return true;
    }
    if (/^Key[WASD]$/.test(code)) lastMovementAt = performance.now();
    let [k, n] = keyCodes[code] || [code, 0];
    if (!n && code.startsWith('Key') && code.length > 3) {
      k = code.slice(3).toLowerCase();
      n = code.charCodeAt(3);
    } else if (!n && code.startsWith('Digit') && code.length > 5) {
      k = code.slice(5);
      n = code.charCodeAt(5);
    }
    const c = canvas();
    if (down) {
      if (!c) return false;
      keyTarget = c;
      stats.keyEvents++;
      dispatchKey(c, code, true, k, n);
      if (code === 'ShiftLeft') {
        breathAt = performance.now();
        weaponEvent('breath_on');
      }
      return true;
    }
    stats.keyEvents++;
    if (code === 'ShiftLeft' && breathAt !== null) {
      weaponEvent('breath_off').held_ms = Math.round(performance.now() - breathAt);
      breathAt = null;
    }
    if (c) {
      dispatchKey(c, code, false, k, n);
      if (keyTarget && keyTarget !== c && !keyTarget.isConnected) {
        dispatchKey(keyTarget, code, false, k, n);
      }
    } else {
      if (keyTarget) dispatchKey(keyTarget, code, false, k, n);
      dispatchKey(document, code, false, k, n);
    }
    return true;
  }

  const held = new Set();
  // A synchronous keydown+keyup in one JS task can be collapsed before
  // Unity's next frame: taps (respawn Escape, jump, reload, weapon switch)
  // must stay down across at least one rendered frame.
  const TAP_MS = 90;
  const tapTimers = new Map();
  const tapKeys = {
    __proto__: null,
    reload: 'KeyR', grenade: 'KeyG', heal: 'Key4', interact: 'KeyF', jump: 'Space',
    slot1: 'Digit1', slot2: 'Digit2', slot3: 'Digit3', slot4: 'Digit4',
    slot5: 'Digit5', slot6: 'Digit6', slot7: 'Digit7',
  };
  const tapAliases = {__proto__: null, quick_grenade: 'grenade', heal_item: 'heal', use: 'interact'};

  function releaseTap(code, entry) {
    if (entry.released) return;
    entry.released = true;
    clearTimeout(entry.timer);
    if (tapTimers.get(code) === entry) tapTimers.delete(code);
    if (!held.has(code)) keyEvent(code, false);
  }
  function weaponEvent(action) {
    const event = {action, seq: lastSeq, at: Math.round(performance.now())};
    stats.weaponEvents.push(event);
    if (stats.weaponEvents.length > 1024) stats.weaponEvents.shift();
    return event;
  }
  function tapKey(code, respawn = false) {
    if (held.has(code) || tapTimers.has(code)) return false;
    if (!keyEvent(code, true)) return false;
    if (code === 'Space') {
      stats.jumpEvents.push({seq: lastSeq, at: Math.round(performance.now())});
      if (stats.jumpEvents.length > 512) stats.jumpEvents.shift();
    }
    if (/^Digit[1-7]$/.test(code) || code === 'KeyR') weaponEvent(code);
    const entry = {released: false, timerDone: false, frameDone: false,
                   timer: null, respawn};
    tapTimers.set(code, entry);
    const finish = () => {
      if (entry.released || !entry.timerDone || !entry.frameDone) return;
      releaseTap(code, entry);
    };
    entry.timer = setTimeout(() => {
      entry.timerDone = true;
      finish();
    }, TAP_MS);
    if (typeof requestAnimationFrame === 'function') {
      // Wait for a rendered frame boundary as well as TAP_MS, so slow frames
      // cannot expire the tap before Unity polls input.
      requestAnimationFrame(() => {
        setTimeout(() => {
          entry.frameDone = true;
          finish();
        }, 0);
      });
    } else {
      entry.frameDone = true;
    }
    return true;
  }
  function releaseTaps(keepRespawnTap, keepReloadTap) {
    for (const [code, entry] of Array.from(tapTimers)) {
      if (keepRespawnTap && entry.respawn) continue;
      if (keepReloadTap && code === 'KeyR') continue;
      releaseTap(code, entry);
    }
  }
  let fireTimer = null;
  let activePress = null;
  let autoStart = null;
  let autoUntil = -Infinity;
  const AUTO_LEASE_MS = 110;
  const fireReady = new Map();
  let fireDown = false;
  let adsDown = false;
  let lastSlot = null;
  let lastSlotAt = -Infinity;
  let lastLegacySwitchAt = -Infinity;
  const LEGACY_SWITCH_MS = 300;
  let lastExecutedAt = 0;
  let lastRespawnAt = -Infinity;
  const RESPAWN_MS = 700;
  // One synthetic mousemove is processed by the game within a frame; larger
  // turns are split into bounded steps spaced across frames.
  const TURN_STEP_PX = 200;
  const MAX_TURN_PX = 600;
  const TURN_STEP_MS = 28;
  let turnTimer = null;
  let turnLeftX = 0;
  let turnLeftY = 0;
  let turnSteps = 0;

  function cancelTurn() {
    if (turnTimer) { clearTimeout(turnTimer); turnTimer = null; }
    turnLeftX = 0;
    turnLeftY = 0;
    turnSteps = 0;
  }

  function turnStep() {
    turnTimer = null;
    if (!turnSteps) return;
    const n = turnSteps;
    const sx = n === 1 ? turnLeftX : Math.trunc(turnLeftX / n);
    const sy = n === 1 ? turnLeftY : Math.trunc(turnLeftY / n);
    turnLeftX -= sx;
    turnLeftY -= sy;
    turnSteps = n - 1;
    if (sx || sy) {
      mouse('mousemove', sx, sy);
      stats.mouseEvents++;
    }
    if (turnSteps) turnTimer = setTimeout(turnStep, TURN_STEP_MS);
  }

  function startTurn(dx, dy) {
    cancelTurn();
    const maxAbs = Math.max(Math.abs(dx), Math.abs(dy));
    if (!maxAbs) return false;
    if (maxAbs > MAX_TURN_PX) {
      const scale = MAX_TURN_PX / maxAbs;
      dx = Math.trunc(dx * scale);
      dy = Math.trunc(dy * scale);
      stats.clamped++;
    }
    turnSteps = Math.max(1, Math.ceil(
      Math.max(Math.abs(dx), Math.abs(dy)) / TURN_STEP_PX));
    turnLeftX = dx;
    turnLeftY = dy;
    turnStep();
    return true;
  }

  function releaseKeys() {
    for (const code of Array.from(held)) {
      if (!tapTimers.has(code)) keyEvent(code, false);
    }
    held.clear();
  }

  function releaseFire(reason = 'released') {
    if (fireTimer) { clearTimeout(fireTimer); fireTimer = null; }
    if (fireDown) {
      fireDown = false;
      if (activePress) activePress.held_ms = Math.round(performance.now()) - activePress.at;
      if (autoStart !== null) {
        // Unity repeats while down. Protect the interval after the last
        // possible repeat, even if a different plan arrives on release.
        const dt = performance.now() - autoStart;
        const period = activePress.cooldown_ms;
        // cooldown_ms is rounded up. Use the unrounded weapon period for
        // estimating how many repeats were possible before button-up.
        const repeats = Math.floor(dt / activePress.repeat_ms);
        fireReady.set(activePress.weapon, autoStart + (repeats + 1) * period);
        activePress.guard_ms = (repeats + 1) * period;
        activePress.stop = reason;
        if (dt >= period) stats.longHolds++;
        autoStart = null;
      }
      activePress = null;
      mouse('mouseup', 0, 0);
    }
  }

  function renewFire(sent) {
    if (fireTimer) clearTimeout(fireTimer);
    autoUntil = Math.min(sent, performance.now()) + AUTO_LEASE_MS;
    fireTimer = setTimeout(() => {
      stats.autoTimeouts++;
      releaseFire('timeout');
    }, Math.max(1, autoUntil - performance.now()));
  }

  function setAds(on) {
    if (adsDown === on) return false;
    adsDown = on;
    weaponEvent(on ? 'ads_on' : 'ads_off');
    mouse(on ? 'mousedown' : 'mouseup', 0, 0, 2);
    return true;
  }

  function releaseInputs(keepRespawnTap, keepReloadTap) {
    cancelTurn();
    releaseKeys();
    releaseTaps(keepRespawnTap, keepReloadTap);
    releaseFire();
    setAds(false);
  }

  function resetSlot() {
    fireReady.clear();
    lastSlot = null;
    lastLegacySwitchAt = -Infinity;
  }

  function execute(resp) {
    if (!cfg.apply) return;
    let plan = resp && (resp.plan || resp.latest);
    const allow = resp && resp.allow;
    if (!plan || !allow) { releaseInputs(); return; }
    if (manualAssist) {
      // Recheck on dispatch, even for a response queued before C or a lost lock.
      const ready = canAssist(resp.sent_ms);
      if (ready) showAssist(plan.breath && plan.reason === 'sniper_settle'
        ? 'Задержка дыхания' : assistHints[plan.reason]);
      if (!ready || !allow.mouse || !allow.fire ||
          !['aim', 'fire'].includes(plan.action) || plan.slot != null ||
          !Number.isSafeInteger(plan.target) || plan.weapon_code === 13) {
        releaseInputs();
        return;
      }
      plan = {...plan, keys: [], taps: [], jump: false, crouch: false, sprint: false};
    }
    const c = canvas();
    if (document.hidden || !c) {
      stats.skippedHidden++;
      releaseInputs();
      return;
    }
    const wait = plan.action === 'wait';
    const deadRespawn = wait && plan.reason === 'dead' && allow.keys;
    const locked = document.pointerLockElement === c;
    // The configuration bypass applies to legacy controls. New FPS fields require lock.
    const unlocked = cfg.requirePointerLock !== false && !locked;
    if (unlocked && !(wait && plan.reason === 'world_reset')) stats.skippedLock++;
    // Count only commands that need control, independently of death-screen waits.
    if (['aim', 'fire', 'navigate', 'cover', 'switch', 'reload', 'evade'].includes(plan.action)) {
      const row = stats.controlByAction[plan.action] ||= {received: 0, unlocked: 0};
      row.received++;
      if (unlocked) row.unlocked++;
    }
    // The runner reacquires after an alive status with a real game gesture.
    if (unlocked && !wait && cfg.respawnMode !== 'runner_click') {
      const nowMs = performance.now();
      if (nowMs - (stats.lastAutoLockAt || 0) >= 600 && c && typeof c.requestPointerLock === 'function') {
        stats.lastAutoLockAt = nowMs;
        try {
          const p = c.requestPointerLock();
          if (p && typeof p.catch === 'function') p.catch(() => {});
          stats.autoLockTries = (stats.autoLockTries || 0) + 1;
        } catch (e) {}
      }
    }
    if (wait || unlocked) {
      // The death screen drops pointer lock and shows the respawn map.
      // Escape selects the default ground spawn (Enter is chat, not
      // respawn); movement, turns and fire still need lock.
      // The next policy tick (~63 ms) can arrive before Unity has
      // sampled R. Keep only the original timed tap while waiting in cover.
      const finishReload = wait && locked && allow.keys &&
        (plan.reason === 'reloading' || plan.reason === 'in_cover');
      releaseInputs(deadRespawn || (unlocked && !wait), finishReload);
      if (!deadRespawn) return;
      if (cfg.respawnMode === 'runner_click') {
        // The Playwright runner clicks the actual Respawn button with trusted
        // browser mouse events; synthetic Escape would toggle the pause menu.
        return;
      }
      const now = performance.now();
      lastExecutedAt = now;
      // Prefer the game's own Default Spawn button handler: synthetic Escape
      // opens/closes the pause menu over the death screen instead of spawning.
      if (now - lastRespawnAt >= RESPAWN_MS) {
        let sentDefault = false;
        try {
          const gi = window.gameInstance;
          if (gi && typeof gi.SendMessage === 'function') {
            gi.SendMessage('ScriptObject', 'onDefaultSpawnButton');
            sentDefault = true;
          }
        } catch (e) {}
        if (sentDefault) {
          lastRespawnAt = now;
          stats.spawnDefault = (stats.spawnDefault || 0) + 1;
          stats.applied++;
          return;
        }
      }
      if (now - lastRespawnAt >= RESPAWN_MS && tapKey('Escape', true)) {
        // Start the cooldown only when a keydown actually starts; a poll
        // that merely hits an in-flight tap must not postpone the retry.
        lastRespawnAt = now;
        stats.respawns++;
        if (unlocked) stats.respawnsUnlocked++;
        stats.applied++;
      }
      return;
    }
    lastExecutedAt = performance.now();
    // Cancel both buttons before a slot or reload keydown. A tap can
    // span several polls, including one that already asks to fire.
    const taps = Array.isArray(plan.taps) ? plan.taps : [];
    const switching = plan.slot != null || plan.action === 'switch' ||
      taps.some(t => typeof t === 'string' && /^slot[1-7]$/.test(t));
    const reload = !switching && plan.action === 'reload';
    const transition = switching || reload || taps.includes('reload') ||
      Array.from(tapTimers.keys()).some(k =>
        k === (cfg.keys?.reload || 'KeyR') || k === 'KeyR' || /^Digit[1-7]$/.test(k));
    const requested = !transition && allow.fire && plan.action === 'fire' && plan.press_ms > 0 &&
      (!plan.sustain || (locked && allow.mouse));
    const sustain = plan.sustain === true && !transition && locked && allow.mouse && allow.fire &&
      Number.isSafeInteger(plan.target) && Number.isSafeInteger(plan.cooldown_ms) &&
      plan.cooldown_ms > AUTO_LEASE_MS && (requested || (plan.action === 'aim' && plan.reason === 'guard'));
    if (transition || !allow.fire) releaseFire('transition');
    else if (autoStart !== null) {
      if (lastExecutedAt >= autoUntil) {
        stats.autoTimeouts++;
        releaseFire('timeout');
      } else if (activePress.target !== plan.target) releaseFire('target');
      else if (adsDown !== Boolean(plan.ads)) releaseFire('scope');
      else if (!sustain || activePress.cooldown_ms !== plan.cooldown_ms) releaseFire('unverified');
    }
    let acted = setAds(Boolean(!transition && locked && allow.mouse && plan.ads));
    const validTurn = allow.mouse && (plan.dx || plan.dy) &&
      Number.isInteger(plan.dx) && Number.isInteger(plan.dy) &&
      Math.abs(plan.dx) <= 20000 && Math.abs(plan.dy) <= 20000;
    if (validTurn) {
      if (startTurn(plan.dx, plan.dy)) acted = true;
    } else {
      cancelTurn();
    }
    if (allow.keys) {
      const wanted = new Set();
      for (const k of plan.keys || []) wanted.add(normalizeKey(String(k)));
      if (locked && plan.sprint && wanted.size) wanted.add(cfg.keys?.sprint || 'ControlLeft');
      if (locked && plan.crouch) wanted.add(cfg.keys?.crouch || 'KeyC');
      if (locked && allow.mouse && allow.fire && !transition && adsDown && plan.breath === true &&
          plan.weapon_code === 6 && (plan.action === 'aim' || plan.action === 'fire') &&
          !wanted.size && !plan.jump && !plan.sprint && !tapTimers.has('Space')) {
        wanted.add('ShiftLeft');
      }
      for (const code of Array.from(held)) {
        if (!wanted.has(code)) {
          if (!tapTimers.has(code)) keyEvent(code, false);
          held.delete(code);
          acted = true;
        }
      }
      for (const code of wanted) {
        if (!held.has(code) && (tapTimers.has(code) || keyEvent(code, true))) {
          held.add(code);
          acted = true;
        }
      }
      if (plan.jump && tapKey('Space')) acted = true;
      if (reload && tapKey('KeyR')) acted = true;

      const slot = plan.slot;
      if (locked && Number.isInteger(slot) && slot >= 1 && slot <= 7 &&
          (slot !== lastSlot || (plan.action === 'switch' && lastExecutedAt - lastSlotAt >= 1000)) &&
          tapKey('Digit' + slot)) {
        lastSlotAt = lastExecutedAt;
        lastSlot = slot;
        acted = true;
      }
      if (slot == null && plan.action === 'switch' &&
          lastExecutedAt - lastLegacySwitchAt >= LEGACY_SWITCH_MS && tapKey('Digit1')) {
        lastLegacySwitchAt = lastSlotAt = lastExecutedAt;
        lastSlot = 1;
        acted = true;
      }

      if (locked && Array.isArray(plan.taps)) {
        for (const tap of plan.taps) {
          if (typeof tap !== 'string') continue;
          const action = tapAliases[tap] || tap;
          // Legacy jump and reload requests already use their fixed bindings.
          if (!tapKeys[action] || (action === 'reload' && (reload || switching)) ||
              (slot != null && /^slot[1-7]$/.test(action)) ||
              (action === 'jump' && plan.jump)) continue;
          if (tapKey(cfg.keys?.[action] || tapKeys[action])) acted = true;
        }
      }
    } else if (held.size) {
      releaseKeys();
      acted = true;
    }
    const fireAt = performance.now();
    // A delayed poll can compress two otherwise valid decisions. Never
    // queue a late shot: the target must still be valid on the next tick.
    const weapon = Number.isInteger(plan.weapon_code) ? plan.weapon_code : null;
    if (autoStart !== null && activePress.weapon !== weapon) releaseFire('weapon');
    if (sustain && autoStart !== null) {
      renewFire(resp.sent_ms);
      stats.autoRenewals++;
      if (requested) {
        stats.autoContinued++;
        activePress.continued.push(lastSeq);
      }
      activePress.renewals++;
      acted = true;
    } else if (requested && plan.breath && (weapon !== 6 || !adsDown || !held.has('ShiftLeft') ||
               breathAt === null || fireAt - breathAt < 80)) {
      // A missed aim poll must not collapse Shift and the shot into one frame.
      weaponEvent('breath_skip');
    } else if (requested && fireAt < (fireReady.get(weapon) ?? -Infinity)) {
      stats.cooldownSkips++;
    } else if (requested && !fireTimer && !fireDown) {
      const interval = Number.isSafeInteger(plan.cooldown_ms) ? plan.cooldown_ms : 0;
      fireReady.set(weapon, fireAt + Math.max(0, interval));
      const ms = Math.max(1, Math.min(2000, plan.press_ms | 0));
      fireDown = true;
      activePress = weaponEvent('fire');
      activePress.weapon = weapon;
      if (sustain) {
        autoStart = fireAt;
        activePress.target = plan.target;
        activePress.cooldown_ms = interval;
        activePress.repeat_ms = Number.isFinite(plan.repeat_ms) && Math.ceil(plan.repeat_ms) === interval
          ? plan.repeat_ms : interval;
        activePress.renewals = 0;
        activePress.continued = [];
        stats.autoStarts++;
        renewFire(resp.sent_ms);
      } else {
        fireTimer = setTimeout(releaseFire, ms);
      }
      activePress.movement = Array.from(held).filter(k => /^Key[WASD]$/.test(k)).sort();
      activePress.move_age_ms = lastMovementAt == null ? null : Math.round(fireAt - lastMovementAt);
      activePress.ads = adsDown;
      activePress.breath_ms = breathAt === null ? null : Math.round(fireAt - breathAt);
      mouse('mousedown', 0, 0);
      stats.fireEvents++;
      acted = true;
    }
    if (acted) stats.applied++;
  }

  function isCurrent(link, conn) {
    return !!link && active === link && link.conn === conn;
  }

  function acceptPlan(result, receivedAt, link, conn) {
    if (!isCurrent(link, conn)) return false;
    if (!result || typeof result !== 'object') return false;
    if (result.connection !== conn) return false;
    const seq = Number.isInteger(result.sequence) ? result.sequence : 0;
    if (seq <= lastSeq || !(result.plan || result.latest)) return false;
    const generation = Number.isSafeInteger(result.generation) ? result.generation : null;
    if (link.generation !== null && (generation === null || generation < link.generation)) {
      return false;
    }
    const changedGeneration = generation !== link.generation;
    link.generation = generation;
    lastSeq = seq;
    stats.lastSeq = seq;
    const now = Number.isFinite(receivedAt) ? receivedAt : performance.now();
    const p = result.plan || result.latest;
    // Keep slot selection across ordinary waits and input releases.
    if (changedGeneration || (p.action === 'wait' && p.reason === 'world_reset')) {
      releaseInputs();
      resetSlot();
    }
    const hasTime = typeof result.sent_ms === 'number' &&
                    Number.isFinite(result.sent_ms) && result.sent_ms >= 0;
    const sent = hasTime ? result.sent_ms : null;
    const age = sent === null ? Infinity : now - sent;
    stats.recent.push({seq, action: p.action, status: p.status,
                       age: Number.isFinite(age) ? Math.round(age) : null,
                       at: Math.round(now)});
    if (stats.recent.length > 24) stats.recent.shift();
    const limit = p.sustain ? Math.min(maxPlanAgeMs, AUTO_LEASE_MS - 15) :
      p.action === 'fire' ? Math.min(maxPlanAgeMs, 300) : maxPlanAgeMs;
    if (!hasTime || age > limit || age < (p.sustain ? -25 : -250)) {
      stats.stale++;
      // Never interpret a missing timestamp as age zero.
      lastPlan = null;
      releaseInputs();
      return false;
    }
    if (!isCurrent(link, conn)) return false;
    stats.plans++;
    stats.lastPlanAt = now;
    const key = String(p.action) + ':' + String(p.status);
    stats.seen[key] = (stats.seen[key] || 0) + 1;
    lastPlan = result;
    execute(result);
    if (typeof cfg.onPlan === 'function') {
      try { cfg.onPlan(result); } catch (e) {}
    }
    return true;
  }

  function clearStream() {
    loseControl();
    resetSlot();
    queue = [];
    queueBytes = 0;
    if (timer) clearTimeout(timer);
    timer = null;
    lastPlan = null;
  }

  function retireStream() {
    active = null;
    clearStream();
    releaseInputs();
  }

  function nextConnection() {
    if (lastConnection === null) return 0;
    let storage;
    let lastIssued = 0;
    try {
      // Only a top-level document that opens a game socket claims an ID.
      if (window.top === window) storage = window.sessionStorage;
      const saved = Number(storage?.getItem(streamKey));
      if (Number.isSafeInteger(saved) && saved > 0) lastIssued = saved;
    } catch (e) {}
    if (lastConnection && lastIssued > lastConnection) {
      // A newer document has claimed this tab's stream. An older document
      // resumed from the back/forward cache must never overtake it.
      lastConnection = null;
      return 0;
    }
    const conn = Math.max(pageEpoch, lastConnection, lastIssued) + 1;
    if (!Number.isSafeInteger(conn)) return 0;
    lastConnection = conn;
    try { storage?.setItem(streamKey, String(conn)); } catch (e) {}
    return conn;
  }

  function newStreamEpoch() {
    const link = active;
    if (!link) return 0;
    const conn = nextConnection();
    if (!conn) { retireStream(); return 0; }
    link.conn = conn;
    link.generation = null;
    link.sending = false;
    stats.streamResets++;
    clearStream();
    return conn;
  }

  function invalidateStream() {
    const conn = newStreamEpoch();
    if (conn) {
      queue.push({conn, dir: null, b64: '', t: 0, bytes: 0, reset: true});
      releaseInputs();
      schedule();
    }
  }

  async function flush() {
    if (timer) clearTimeout(timer);
    timer = null;
    const link = active;
    if (!link || link.sending || !queue.length || queue[0].b64 === null) return;
    const batchConn = link.conn;
    const batch = [];
    let batchBytes = 0;
    let sawReset = false;
    while (queue.length && batch.length < MAX_BATCH_FRAMES) {
      const frame = queue[0];
      if (frame.b64 === null) break;
      const size = frame.reset ? 0 : frame.bytes;
      if (batch.length && batchBytes + size > MAX_BATCH_BYTES) break;
      queue.shift();
      queueBytes -= frame.bytes;
      if (frame.reset) { sawReset = true; continue; }
      if (!frame.b64) continue;
      batch.push([frame.dir, frame.b64, frame.t]);
      batchBytes += size;
    }
    if (!batch.length && !sawReset) {
      schedule();
      return;
    }
    link.sending = true;
    const sent = performance.now();
    const fetchStarted = sent;
    const hadFrames = batch.length > 0;
    try {
      const response = await fetch(base + '/batch', {
        method: 'POST', credentials: 'omit', cache: 'no-store',
        headers: { 'Authorization': 'Bearer ' + cfg.key, 'Content-Type': 'application/json' },
        body: JSON.stringify({
          connection: batchConn, stream_epoch: batchConn, sent_ms: sent,
          frames: batch,
          ...(manualAssist ? {facts: {manual: !canAssist(sent)}} : {}),
        }),
        // First map packet can spend a few seconds building the scene
        // index/navigation graph on very large maps (e.g. area 1, 300k
        // triangles).  Do not reset the stream while loopback work runs.
        signal: AbortSignal.timeout(15000),
      });
      if (!response.ok) throw Error('http ' + response.status);
      const result = await response.json();
      if (!isCurrent(link, batchConn)) return;
      const receivedAt = performance.now();
      const elapsed = receivedAt - fetchStarted;
      stats.batchMsTotal += elapsed;
      stats.batchMsMax = Math.max(stats.batchMsMax, elapsed);
      stats.batches++;
      acceptPlan(result, receivedAt, link, batchConn);
    } catch (e) {
      if (!isCurrent(link, batchConn)) return;
      stats.errors++;
      stats.lastError = String(e && e.message || e).slice(0, 120);
      // Dropped frames break delta decoding for this connection.
      if (hadFrames) invalidateStream();
    } finally {
      if (isCurrent(link, batchConn)) {
        link.sending = false;
        schedule(8);
      }
    }
  }

  async function pollPlan() {
    const link = active;
    if (!link) return;
    const conn = link.conn;
    stats.polls++;
    const pollStarted = performance.now();
    try {
      const response = await fetch(base + '/plan', {
        method: 'GET', credentials: 'omit', cache: 'no-store',
        headers: { 'Authorization': 'Bearer ' + cfg.key },
        signal: AbortSignal.timeout(1200),
      });
      if (!response.ok) throw Error('http ' + response.status);
      const result = await response.json();
      if (!isCurrent(link, conn)) return;
      const pollElapsed = performance.now() - pollStarted;
      stats.pollMsTotal += pollElapsed;
      stats.pollMsMax = Math.max(stats.pollMsMax, pollElapsed);
      if (acceptPlan(result, performance.now(), link, conn)) stats.pollPlans++;
    } catch (e) {
      if (isCurrent(link, conn)) stats.pollErrors++;
    }
  }

  async function streamPlans() {
    const link = active;
    if (!link) return;
    const conn = link.conn;
    try {
      const response = await fetch(base + '/plans', {
        credentials: 'omit', cache: 'no-store',
        headers: { 'Authorization': 'Bearer ' + cfg.key },
        signal: AbortSignal.timeout(35000),
      });
      if (!response.ok) throw Error('http ' + response.status);
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let tail = '';
      while (isCurrent(link, conn)) {
        const {done, value} = await reader.read();
        if (done) return;
        const lines = (tail + decoder.decode(value, {stream: true})).split('\n');
        tail = lines.pop();
        // If the render thread stalled, discard superseded decisions.
        if (lines.length && acceptPlan(JSON.parse(lines.pop()), performance.now(), link, conn)) {
          stats.pushedPlans++;
        }
      }
      await reader.cancel();
    } catch (e) {
      if (isCurrent(link, conn)) stats.pushErrors++;
    }
  }

  function startPolling() {
    if (!cfg.apply) return;
    if (cfg.streamPlans) {
      const connect = async () => {
        await streamPlans();
        setTimeout(connect, active ? 200 : 500);
      };
      setTimeout(connect, 200);
    }
    const tick = async () => {
      if (!cfg.streamPlans || performance.now() - stats.lastPlanAt > 150) await pollPlan();
      setTimeout(tick, 50);
    };
    setTimeout(tick, 50);
    // Release held inputs when decisions stop arriving.
    setInterval(() => {
      if (!held.size && !fireDown && !adsDown) return;
      if (performance.now() - lastExecutedAt > holdLeaseMs) {
        releaseInputs();
        stats.leaseReleases++;
      }
    }, 50);
  }

  function schedule(delay = 20) {
    if (timer || !active || active.sending || !queue.length || queue[0].b64 === null) return;
    if (delay === 20 && queue.length >= 48) { flush(); return; }
    timer = setTimeout(flush, delay);
  }

  function finishFrame(link, frame, u8) {
    if (!isCurrent(link, frame.conn)) return;
    const encoded = u8 && u8.length <= MAX_FRAME_BYTES ? b64(u8) : '';
    const bytes = encoded ? encoded.length + 32 : 0;
    if (!encoded || bytes > frame.bytes) {
      stats.skipped++;
      queueBytes -= frame.bytes;
      frame.bytes = 0;
      frame.b64 = '';
    } else {
      if (frame.dir === 'in') stats.framesIn++; else stats.framesOut++;
      queueBytes += bytes - frame.bytes;
      frame.bytes = bytes;
      frame.b64 = encoded;
    }
    schedule();
  }

  async function readBlob(link, frame, data) {
    if (!isCurrent(link, frame.conn)) return;
    let u8;
    try { u8 = new Uint8Array(await data.arrayBuffer()); } catch (e) {}
    finishFrame(link, frame, u8);
  }

  function push(link, conn, dir, data, t) {
    if (!isCurrent(link, conn)) return;
    const u8 = bytesOf(data);
    if (!u8 && (!data || typeof data.arrayBuffer !== 'function')) return;
    const size = u8 ? u8.length :
      Number.isSafeInteger(data.size) ? data.size : MAX_FRAME_BYTES;
    if (size <= 0 || size > MAX_FRAME_BYTES) { stats.skipped++; return; }
    const bytes = Math.ceil(size / 3) * 4 + 32;
    const overflow = queue.length >= MAX_QUEUE_FRAMES || queueBytes + bytes > MAX_QUEUE_BYTES;
    if (overflow) {
      stats.errors++;
      // Keep the triggering frame as the first frame of the new stream.
      conn = newStreamEpoch();
      if (!conn) return;
    }
    // Reserve a queue slot before Blob conversion so later frames cannot
    // pass this frame even when they are already available as ArrayBuffers.
    const frame = {conn, dir, b64: null, t, bytes};
    queue.push(frame);
    queueBytes += bytes;
    // Keyup handlers can send synchronously. Reserve the triggering frame
    // before releasing inputs so those sends follow it in the new stream.
    if (overflow) releaseInputs();
    if (u8) finishFrame(link, frame, u8);
    else readBlob(link, frame, data);
  }

  function bytesOf(data) {
    if (data instanceof ArrayBuffer) return new Uint8Array(data);
    if (ArrayBuffer.isView(data)) return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    return null;
  }

  function attach(ws) {
    const conn = nextConnection();
    if (!conn) { retireStream(); return null; }
    const link = {ws, conn, generation: null, sending: false};
    active = link;
    clearStream();
    releaseInputs();
    ws.addEventListener('message', ev => {
      if (active === link) push(link, link.conn, 'in', ev.data, performance.now());
    });
    ws.addEventListener('close', () => {
      if (active === link) retireStream();
    });
    return link;
  }

  function WrappedWebSocket(url, protocols) {
    const ws = protocols === undefined ? new Native(url) : new Native(url, protocols);
    if (String(url).includes('/game.php')) {
      const link = attach(ws);
      if (!link) return ws;
      const send = ws.send.bind(ws);
      ws.send = function (data) {
        const conn = link.conn;
        const t = performance.now();
        const result = send(data);
        push(link, conn, 'out', data, t);
        return result;
      };
    }
    return ws;
  }
  WrappedWebSocket.prototype = Native.prototype;
  try { Object.setPrototypeOf(WrappedWebSocket, Native); } catch (e) {}
  for (const k of ['CONNECTING', 'OPEN', 'CLOSING', 'CLOSED']) {
    try { Object.defineProperty(WrappedWebSocket, k, { value: Native[k] }); } catch (e) {}
  }
  window.WebSocket = WrappedWebSocket;

  if (manualAssist) {
    stats.assistEnabled = false;
    stats.assistToggles = 0;
    let consumedC = false;
    window.addEventListener('keydown', ev => {
      if (!ev.isTrusted) return;
      if (ev.code === 'ShiftLeft' || ev.code === 'ShiftRight') physical.add(ev.code);
      if (ev.code === 'Escape') { inChat = false; setAssist(false); return; }
      if (ev.isComposing || ev.target?.isContentEditable ||
          /^(INPUT|TEXTAREA|SELECT)$/.test(ev.target?.tagName)) return;
      if (ev.code === 'Enter' && !ev.repeat && document.pointerLockElement === canvas()) {
        inChat = !inChat;
        setAssist(false);
        return;
      }
      if (!assistReady() || ev.ctrlKey || ev.metaKey || ev.altKey) return;
      if (/^(Digit[1-7]|KeyR|KeyQ)$/.test(ev.code) && !ev.repeat) pauseAssist(300);
      if (ev.code !== 'KeyC') return;
      ev.preventDefault();
      ev.stopImmediatePropagation();
      if (ev.repeat || consumedC) return;
      consumedC = true;
      stats.assistToggles++;
      setAssist(!stats.assistEnabled);
    }, true);
    window.addEventListener('keyup', ev => {
      if (!ev.isTrusted) return;
      if (ev.code === 'KeyC' && consumedC) {
        consumedC = false;
        ev.preventDefault();
        ev.stopImmediatePropagation();
      }
      if (physical.delete(ev.code) && held.delete('ShiftLeft')) breathAt = null;
    }, true);
    window.addEventListener('mousedown', ev => {
      if (!ev.isTrusted) return;
      physical.add(ev.button);
      if (ev.button === 0) pauseAssist(0);
    }, true);
    window.addEventListener('mouseup', ev => {
      if (!ev.isTrusted) return;
      physical.delete(ev.button);
      if (ev.button === 2) adsDown = false;
      if (ev.button === 0) pauseAssist(0);
    }, true);
    window.addEventListener('wheel', ev => {
      if (ev.isTrusted) pauseAssist(300);
    }, true);
    window.addEventListener('blur', () => { consumedC = false; loseControl(); });
  }

  // A trusted middle click requests pointer lock without triggering fire.
  document.addEventListener('mousedown', ev => {
    if (ev.button !== 1) return;
    const c = canvas();
    if (!c || document.pointerLockElement === c) return;
    try {
      const pending = c.requestPointerLock();
      if (pending && typeof pending.catch === 'function') pending.catch(() => {});
    } catch (e) {}
  }, true);

  document.addEventListener('pointerlockchange', () => {
    stats.lockChanges++;
    const c = canvas();
    showAssist();
    if (!c || document.pointerLockElement !== c) {
      loseControl();
      // Losing lock on death must not truncate an in-flight respawn Escape
      // before the game sees it; all other taps and inputs are released.
      releaseInputs(true);
    }
  });
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) { loseControl(); releaseInputs(); }
  });
  // pagehide passes a PageTransitionEvent; call with an explicit false so
  // no in-flight Escape tap or other input survives page teardown.
  window.addEventListener('pagehide', () => {
    loseControl();
    resetSlot();
    releaseInputs(false);
  });

  const raf = { n: 0, last: performance.now(), max: 0, total: 0 };
  function rafTick(t) {
    const dt = t - raf.last;
    raf.last = t;
    if (dt > 0 && dt < 5000) {
      raf.n++;
      raf.total += dt;
      if (dt > raf.max) raf.max = dt;
    }
    requestAnimationFrame(rafTick);
  }
  if (typeof requestAnimationFrame === 'function') requestAnimationFrame(rafTick);
  stats.raf = raf;

  startPolling();
  window.__WB3DClient = {
    stats,
    get activeConnection() { return active ? active.conn : 0; },
    get breathAt() { return breathAt; },
    get lastPlan() { return lastPlan; },
    flush,
    releaseInputs,
    cancelTurn,
  };
})();
