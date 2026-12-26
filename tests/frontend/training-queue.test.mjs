import "fake-indexeddb/auto";

import test from "node:test";
import assert from "node:assert/strict";

import {
  clearQueue,
  enqueueEdit,
  getStats,
  processKeys,
  setEnabled,
} from "../../src/training-queue.js";

setEnabled(true);

function editedRecord(label, box = [0.1, 0.1, 0.3, 0.3]) {
  const manual = [{ normBox: box, label, score: 1, source: "manual" }];
  return {
    predicted: [],
    corrected: manual,
    manualBoxes: manual,
    rejectedIds: [],
    mode: "blur",
    blurStrength: 45,
    prompts: ["barcode", "patient name label"],
    privateNote: false,
  };
}

function fakeImage(sha256) {
  return {
    blob: { kind: "image", sha256 },
    mimeType: "image/png",
    width: 100,
    height: 100,
    bytes: 3,
    sha256,
  };
}

test("processKeys trains only edited samples, one image at a time", async () => {
  await clearQueue();
  const first = await enqueueEdit({
    key: "note:0:a",
    record: editedRecord("signature"),
    image: fakeImage("sha-a"),
    action: "add",
  });
  const second = await enqueueEdit({
    key: "note:1:b",
    record: editedRecord("hospital wristband", [0.4, 0.4, 0.7, 0.7]),
    image: fakeImage("sha-b"),
    action: "add",
  });
  assert.equal(first.queued, true);
  assert.equal(second.queued, true);

  const seen = [];
  let inFlight = 0;
  let maxInFlight = 0;
  const trainer = async ({ sample, maskRects }) => {
    inFlight += 1;
    maxInFlight = Math.max(maxInFlight, inFlight);
    seen.push({
      sampleId: sample.sampleId,
      labels: sample.groundTruth.map((region) => region.label),
      maskLabels: maskRects.map((region) => region.label),
    });
    await new Promise((resolve) => setTimeout(resolve, 5));
    inFlight -= 1;
    return { ok: true, trained: true, step: seen.length, loss: 0.25 };
  };

  const result = await processKeys(["note:0:a", "note:1:b"], trainer);
  assert.equal(result.processed, 2);
  assert.equal(result.stopped, "done");
  assert.equal(maxInFlight, 1, "the queue must never train two images concurrently");
  assert.deepEqual(seen.map((item) => item.labels), [["signature"], ["hospital wristband"]]);
  assert.deepEqual(seen[0].maskLabels, ["signature"]);

  const stats = await getStats();
  assert.equal(stats.pending, 0);
  assert.equal(stats.done, 2);

  const again = await processKeys(["note:0:a"], trainer);
  assert.equal(again.processed, 0);
  assert.equal(again.results[0].reason, "empty");
});

test("a trainer error stops processKeys and leaves later samples pending", async () => {
  await clearQueue();
  await enqueueEdit({
    key: "note:0:boom",
    record: editedRecord("signature"),
    image: fakeImage("sha-boom-1"),
  });
  await enqueueEdit({
    key: "note:0:later",
    record: editedRecord("patient name label"),
    image: fakeImage("sha-boom-2"),
  });

  let calls = 0;
  const result = await processKeys(["note:0:boom", "note:0:later"], async () => {
    calls += 1;
    throw new Error("trainer exploded");
  });

  assert.equal(result.processed, 0);
  assert.equal(result.stopped, "trainer-error");
  assert.equal(result.results[0].reason, "trainer-error");
  assert.equal(calls, 1, "later images must not be sent after a trainer failure");

  const stats = await getStats();
  assert.equal(stats.error, 1);
  assert.equal(stats.pending, 1);
});

test("unedited records never enter the FIFO", async () => {
  await clearQueue();
  const queued = await enqueueEdit({
    key: "note:0:clean",
    record: {
      predicted: [{ id: "1", label: "barcode", normBox: [0.1, 0.1, 0.2, 0.2] }],
      corrected: [],
      manualBoxes: [],
      rejectedIds: [],
    },
    image: fakeImage("sha-clean"),
  });
  assert.equal(queued.queued, false);
  assert.equal(queued.reason, "no-custom-edit");
});
