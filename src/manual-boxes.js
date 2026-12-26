/**
 * Label bookkeeping for user-drawn blur regions.
 *
 * The Page stores geometry in `att.manualBoxes` (normalized arrays) and keeps
 * the concept name in a parallel `att.manualBoxLabels` array. Keeping the
 * helpers here makes the batch operations testable without a DOM and keeps
 * `manualBoxes` backward compatible with older saved chats.
 */

export const MANUAL_REGION_LABEL = "manual region";

export function normalizeManualBoxLabel(label) {
  const text = String(label ?? "").trim();
  return text || MANUAL_REGION_LABEL;
}

export function manualBoxLabelFor(att, index) {
  const labels = Array.isArray(att?.manualBoxLabels) ? att.manualBoxLabels : [];
  return normalizeManualBoxLabel(labels[index]);
}

/** Keep the label array exactly as long as the geometry array. */
export function ensureManualBoxLabels(att) {
  if (!att) return [];
  const boxes = Array.isArray(att.manualBoxes) ? att.manualBoxes : [];
  att.manualBoxLabels = Array.isArray(att.manualBoxLabels) ? att.manualBoxLabels : [];
  while (att.manualBoxLabels.length < boxes.length) {
    att.manualBoxLabels.push(MANUAL_REGION_LABEL);
  }
  if (att.manualBoxLabels.length > boxes.length) {
    att.manualBoxLabels.length = boxes.length;
  }
  return att.manualBoxLabels;
}

/** Map of label -> number of manual boxes carrying it (insertion ordered). */
export function manualBoxLabelCounts(att) {
  const counts = new Map();
  const boxes = Array.isArray(att?.manualBoxes) ? att.manualBoxes : [];
  for (let index = 0; index < boxes.length; index += 1) {
    const label = manualBoxLabelFor(att, index);
    counts.set(label, (counts.get(label) || 0) + 1);
  }
  return counts;
}

/**
 * Rename every manual box labelled `fromLabel` to `toLabel`.
 * Returns the number of boxes changed (0 when nothing matched).
 */
export function relabelManualBoxes(att, fromLabel, toLabel) {
  const boxes = Array.isArray(att?.manualBoxes) ? att.manualBoxes : [];
  const from = normalizeManualBoxLabel(fromLabel);
  const to = normalizeManualBoxLabel(toLabel);
  if (!boxes.length || from === to) return 0;
  ensureManualBoxLabels(att);
  let changed = 0;
  for (let index = 0; index < boxes.length; index += 1) {
    if (manualBoxLabelFor(att, index) !== from) continue;
    att.manualBoxLabels[index] = to;
    changed += 1;
  }
  return changed;
}

/**
 * Remove every manual box labelled `label`.
 * Returns `[{ index, box, label }]` in the original order.
 */
export function removeManualBoxesByLabel(att, label) {
  const boxes = Array.isArray(att?.manualBoxes) ? att.manualBoxes : [];
  const target = normalizeManualBoxLabel(label);
  if (!boxes.length) return [];
  ensureManualBoxLabels(att);
  const removed = [];
  for (let index = boxes.length - 1; index >= 0; index -= 1) {
    if (manualBoxLabelFor(att, index) !== target) continue;
    removed.unshift({ index, box: boxes[index], label: att.manualBoxLabels[index] });
    boxes.splice(index, 1);
    att.manualBoxLabels.splice(index, 1);
  }
  return removed;
}
