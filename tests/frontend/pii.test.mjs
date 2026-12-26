import test from "node:test";
import assert from "node:assert/strict";

import {
  rehydrateText,
  scanAndTokenize,
  scanAndTokenizeExplicit,
} from "../../src/pii.js";

test("scanAndTokenizeExplicit uses the user's entity label as the token prefix", () => {
  const text = "Dr. Vega works at Project Nimbus.";
  const nameStart = text.indexOf("Dr. Vega");
  const orgStart = text.indexOf("Project Nimbus");

  const result = scanAndTokenizeExplicit(text, [
    { start: nameStart, end: nameStart + "Dr. Vega".length, label: "NAME" },
    { start: orgStart, end: orgStart + "Project Nimbus".length, label: "ORG" },
  ]);

  assert.equal(result.sensitive, true);
  assert.equal(result.findings.length, 2);
  assert.match(result.findings[0].token, /^name_[0-9a-f]{8}$/);
  assert.match(result.findings[1].token, /^org_[0-9a-f]{8}$/);
  assert.equal(result.tokenMap[result.findings[0].token], "Dr. Vega");
  assert.equal(result.redacted.includes("Dr. Vega"), false);
  assert.equal(result.redacted.includes("Project Nimbus"), false);
  assert.equal(rehydrateText(result.redacted, result.tokenMap), text);
});

test("labels are normalized into safe placeholder prefixes", () => {
  const result = scanAndTokenizeExplicit("Call 415-555-0192 now.", [
    { start: 5, end: 17, label: " phone number " },
  ]);
  assert.match(result.findings[0].token, /^phone_number_[0-9a-f]{8}$/);
});

test("scanAndTokenizeExplicit prefers longer spans, rejects invalid ranges and drops overlaps", () => {
  const text = "Alice Smith met Bob.";
  const result = scanAndTokenizeExplicit(text, [
    { start: 0, end: 5, label: "NAME" },
    { start: 0, end: 11, label: "NAME" },
    { start: -1, end: 3, label: "NAME" },
    { start: 1.5, end: 3, label: "NAME" },
    { start: 16, end: 19, label: "NAME" },
    { start: 17, end: 20, label: "NAME" },
    { start: 12, end: 99, label: "NAME" },
  ]);

  assert.equal(result.findings.length, 2);
  assert.equal(result.findings[0].value, "Alice Smith");
  assert.equal(result.findings[1].value, "Bob");
  assert.equal(result.redacted.includes("Alice Smith"), false);
  assert.equal(rehydrateText(result.redacted, result.tokenMap), text);
});

test("scanAndTokenize merges Guard findings and reuses their token dictionary", () => {
  const text = "Email alice@acme.org about Project Nimbus.";
  const orgStart = text.indexOf("Project Nimbus");
  const result = scanAndTokenize(
    text,
    [
      {
        label: "ORG",
        value: "Project Nimbus",
        start: orgStart,
        end: orgStart + "Project Nimbus".length,
        token: "org_deadbeef",
      },
    ],
    {
      counters: {},
      valueToToken: new Map([["Project Nimbus", "org_deadbeef"]]),
      tokenMap: { org_deadbeef: "Project Nimbus" },
    },
  );

  assert.equal(result.findings.some((finding) => finding.token === "org_deadbeef"), true);
  assert.match(result.findings.find((finding) => finding.value === "alice@acme.org").token, /^email_[0-9a-f]{8}$/);
  assert.equal(rehydrateText(result.redacted, result.tokenMap), text);
});
