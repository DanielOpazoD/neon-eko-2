// The console sees the sector before annotations. Fit using its actual downsampled raster reader.
export async function makeFramingStudy(mode) {
  const changes = [];
  if (mode !== 'fit') return { mode, changes };
  const { colorContactReader, ColorBoxMonitor, LateralColorFraming } = await import('/src/ui/display/colorBoxFeedback.ts');
  const read = colorContactReader(), monitor = new ColorBoxMonitor(), framing = new LateralColorFraming();
  return {
    mode, changes,
    observe(canvas, frame, station) {
      const box = frame.acquisition.color, time = frame.acquisition.colorTimeS;
      const sample = read(canvas, frame.sector, box, frame.acquisition.settings.tintMap);
      const key = [station, box.boxThetaMinRad, box.boxThetaMaxRad].join('|');
      const edges = monitor.observe(key, time, frame.rrS, () => sample.edges);
      const fit = framing.observe(String(station), time, frame.rrS, sample, edges, box, frame.sector.sectorRad);
      if (fit) changes.push({ station, time, ...fit });
      return fit;
    },
  };
}

// Bins are in milliradians. Project both candidate boxes on the *same* wide acquisition in the audit.
export function framingPixels(images, frame, geometry) {
  const [on, off] = images, sector = frame.sector;
  const width = sector.width, all = new Map(), jet = new Map();
  let near = 0, distal = 0;
  for (let k = 0; k < on.length; k += 4) {
    const r = on[k], green = on[k + 1], b = on[k + 2];
    if (Math.max(r, green, b) - Math.min(r, green, b) < 80) continue;
    const pixel = k / 4, x = pixel % width, y = Math.floor(pixel / width);
    const flip = sector.invertLR ? -1 : 1;
    const angle = Math.round(1000 * Math.atan2(flip * (x - sector.apexX), y - sector.apexY));
    all.set(angle, (all.get(angle) || 0) + 1);
    if (Math.max(Math.abs(r-off[k]), Math.abs(green-off[k+1]), Math.abs(b-off[k+2])) < 22) continue;
    const g = geometry, dx = (x-g.x)/g.px, dy = (y-g.y)/g.px;
    const s = dx*g.ux + dy*g.uy - g.off*g.un;
    if (s < -0.03 || s > 6 || dx*dx + dy*dy + g.off*g.off - s*s > 2.3**2) continue;
    jet.set(angle, (jet.get(angle) || 0) + 1);
    if (s <= 1) near++; else if (s >= 2.5) distal++;
  }
  const color=frame.acquisition.color;
  return { colorTime: frame.acquisition.colorTimeS, lo:color.boxThetaMinRad, hi:color.boxThetaMaxRad,
    rate:frame.simulatedFps, cadence:frame.cadenceHz, near, distal, all:[...all], jet:[...jet] };
}
