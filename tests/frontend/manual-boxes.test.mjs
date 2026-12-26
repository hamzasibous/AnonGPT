import test from "node:test";
import assert from "node:assert/strict";

import {
  MANUAL_REGION_LABEL,
  normalizeManualBoxLabel,
  manualBoxLabelFor,
  manualBoxLabelCounts,
  ensureManualBoxLabels,
  relabelManualBoxes,
  removeManualBoxesByLabel,
} from "../../src/manual-boxes.js";

const boxes = (...labels) => ({
  manualBoxes: labels.map((_, i) => [i * 0.1, 0.1, i * 0.1 + 0.05, 0.2]),
  manualBoxLabels: labels.slice(),
});

test("missing labels fall back to the manual region label", () => {
  const att = { manualBoxes: [[0, 0, 0.1, 0.1]] };
  assert.equal(manualBoxLabelFor(att, 0), MANUAL_REGION_LABEL);
  assert.equal(normalizeManualBoxLabel("  "), MANUAL_REGION_LABEL);
  ensureManualBoxLabels(att);
  assert.deepEqual(att.manualBoxLabels, [MANUAL_REGION_LABEL]);
});

test("ensureManualBoxLabels keeps the label array in sync with geometry", () => {
  const att = { manualBoxes: [[0, 0, 1, 1], [0, 0, 1, 1]], manualBoxLabels: ["FACE"] };
  ensureManualBoxLabels(att);
  assert.deepEqual(att.manualBoxLabels, ["FACE", MANUAL_REGION_LABEL]);

  att.manualBoxLabels.push("EXTRA");
  ensureManualBoxLabels(att);
  assert.deepEqual(att.manualBoxLabels, ["FACE", MANUAL_REGION_LABEL]);
});

test("manualBoxLabelCounts counts each label in insertion order", () => {
  const counts = manualBoxLabelCounts(boxes("FACE", "TATTOO", "FACE"));
  assert.deepEqual([...counts], [["FACE", 2], ["TATTOO", 1]]);
});

test("relabelManualBoxes renames only matching regions", () => {
  const att = boxes("FACE", "TATTOO", "FACE");
  assert.equal(relabelManualBoxes(att, "FACE", "BIRTHMARK"), 2);
  assert.deepEqual(att.manualBoxLabels, ["BIRTHMARK", "TATTOO", "BIRTHMARK"]);
  assert.equal(relabelManualBoxes(att, "FACE", "BIRTHMARK"), 0);
  assert.equal(relabelManualBoxes(att, "TATTOO", "TATTOO"), 0);
});

test("removeManualBoxesByLabel drops geometry and labels together", () => {
  const att = boxes("FACE", "TATTOO", "FACE");
  const removed = removeManualBoxesByLabel(att, "FACE");
  assert.equal(att.manualBoxes.length, 1);
  assert.deepEqual(att.manualBoxLabels, ["TATTOO"]);
  assert.deepEqual(removed.map((item) => item.index), [0, 2]);
  assert.deepEqual(removed.map((item) => item.label), ["FACE", "FACE"]);
});

test("empty attachments are handled without throwing", () => {
  assert.equal(relabelManualBoxes(null, "FACE", "X"), 0);
  assert.deepEqual(removeManualBoxesByLabel({ manualBoxes: [] }, "FACE"), []);
  assert.equal(manualBoxLabelCounts(undefined).size, 0);
});
