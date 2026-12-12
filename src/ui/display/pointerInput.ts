/**
 * Touch and pen on the ultrasound image. The mouse keeps its own handlers (and `e.detail` double-click to finish a
 * trace); a finger or a pen goes through pointer events with capture, because a touch drag fires no mousemove: before
 * this, a finger could tap a caliper point but not drag its end, the colour box, the Doppler cursor or the cine.
 */

/** Whether a pointer event takes the touch/pen path. The mouse (and an unknown type) stays on the mouse handlers. */
export function isTouchLikePointer(pointerType: string): boolean {
  return pointerType === 'touch' || pointerType === 'pen';
}

/**
 * Grab radius for a finger or pen, in CSS px. A 48 dp touch target (Material; Apple asks 44 pt) is a 24 px radius,
 * against 11 px (caliper vertex) and 12 px (colour-box corner) sized for a mouse: about the placement error of a
 * fingertip on a 363×265 px phone image.
 */
export const TOUCH_HIT_RADIUS_CSS_PX = 24;

/**
 * The grab radius in frame px for a press, or undefined to keep the hit test's mouse default. `frameFromCss` is frame
 * px per CSS px (the frame is capped at 1024 px, so it is below 1 on wide screens).
 */
export function touchHitRadiusPx(pointerType: string, frameFromCss: number): number | undefined {
  if (!isTouchLikePointer(pointerType)) return undefined;
  return TOUCH_HIT_RADIUS_CSS_PX * (frameFromCss > 0 ? frameFromCss : 1);
}

/** How long after a handled touch/pen press a mouse event is taken for the browser's compatibility copy of it. */
export const COMPAT_MOUSE_WINDOW_MS = 500;

/**
 * Whether a mouse event at `now` is the compatibility event of the touch/pen press handled at `lastTouchAt`.
 * preventDefault on pointerdown suppresses them per spec; this guards a browser that still sends one, which would
 * place a second caliper point on the same tap.
 */
export function isCompatMouseEvent(now: number, lastTouchAt: number | null): boolean {
  return lastTouchAt !== null && now - lastTouchAt >= 0 && now - lastTouchAt < COMPAT_MOUSE_WINDOW_MS;
}

/** Longest gap, and farthest distance in CSS px, between two taps that make a double tap (finishes a trace). */
export const DOUBLE_TAP_MS = 350;
export const DOUBLE_TAP_CSS_PX = 24;

/**
 * The click count of a tap, as `e.detail` gives it for the mouse: 2 when it follows the previous tap closely in time and
 * place, so a finger closes a VTI or Simpson trace as the on-screen hint («doble clic») says, else 1.
 */
export function tapCount(
  tap: { t: number; x: number; y: number },
  previous: { t: number; x: number; y: number } | null,
): 1 | 2 {
  if (!previous) return 1;
  const dt = tap.t - previous.t;
  return dt >= 0 && dt < DOUBLE_TAP_MS && Math.hypot(tap.x - previous.x, tap.y - previous.y) <= DOUBLE_TAP_CSS_PX ? 2 : 1;
}
