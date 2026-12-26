import { test, expect } from "@playwright/test";

const GUARD_ORIGIN = "http://localhost:8787";

function analyzePayload(text) {
  const findings = [];
  const email = /[\w.+-]+@[\w-]+\.[\w.-]+/g;
  for (const match of String(text || "").matchAll(email)) {
    findings.push({
      start: match.index,
      end: match.index + match[0].length,
      label: "EMAIL",
      value: match[0],
    });
  }
  return { findings, tokenMap: {}, modelVersion: "test" };
}

/**
 * Mock the local Guard. The app must discover it via /health, use it for the
 * editor's predicted findings, and train only when the user presses Send.
 */
async function mockGuard(page) {
  const state = { step: 0, lastLoss: null, healthCalls: 0, trainTextCalls: [], undoCalls: 0, resetCalls: [] };

  await page.route(`${GUARD_ORIGIN}/**`, (route) => {
    const url = new URL(route.request().url());
    const path = url.pathname;

    if (path === "/health") {
      state.healthCalls += 1;
      return route.fulfill({
        json: {
          ok: true,
          capabilities: { training: true, visionTraining: true, textTraining: true },
          engine: { ner: "spacy", vision: "sam3-unavailable", training: "online-incremental" },
          version: "test",
        },
      });
    }

    if (path === "/analyze") {
      let body = {};
      try { body = route.request().postDataJSON() || {}; } catch { /* ignore */ }
      return route.fulfill({ json: analyzePayload(body.text) });
    }

    if (path === "/train/status") {
      return route.fulfill({
        json: {
          text: {
            step: state.step,
            lastLoss: state.lastLoss,
            modelVersion: state.step ? `text-ft-${state.step}` : "base",
            nerMode: "spacy",
            canUndo: state.step > 0,
            history: state.trainTextCalls.map((call, index) => ({
              id: `text-history-${index}`,
              ts: Date.now() / 1000,
              step: index + 1,
              action: call.action,
              summary: "1 labelled span(s)",
              labels: (call.corrected || []).map((finding) => finding.label),
            })),
          },
          vision: {
            step: 0,
            lastLoss: null,
            modelVersion: "base",
            visionMode: "sam3-unavailable",
            canUndo: false,
            history: [],
          },
        },
      });
    }

    if (path === "/train-text") {
      let body = {};
      try { body = route.request().postDataJSON() || {}; } catch { /* ignore */ }
      state.trainTextCalls.push(body);
      state.step += 1;
      state.lastLoss = 0.42;
      return route.fulfill({ json: { ok: true, trained: true, step: state.step, loss: state.lastLoss } });
    }

    if (path === "/train/undo") {
      state.undoCalls += 1;
      state.step = Math.max(0, state.step - 1);
      return route.fulfill({
        json: { ok: true, text: { undone: true, step: state.step }, vision: { undone: false, step: 0 } },
      });
    }

    if (path === "/train/reset") {
      let body = {};
      try { body = route.request().postDataJSON() || {}; } catch { /* ignore */ }
      state.resetCalls.push(body);
      state.step = 0;
      return route.fulfill({ json: { ok: true, text: { reset: true }, vision: { reset: true } } });
    }

    // /segment, /search and any other optional Guard route.
    return route.fulfill({ json: {} });
  });

  return state;
}

test("editing a label does not train until the user sends the message", async ({ page }) => {
  const state = await mockGuard(page);
  await page.goto("/");

  await expect(page.locator("#run")).toBeVisible();
  await expect.poll(() => state.healthCalls).toBeGreaterThan(0);

  const draft = "Email alice@acme.org about the plan.";
  await page.fill("#chat-input", draft);

  const finding = page.locator(".pii-editor").first();
  await expect(finding).toBeVisible();
  const label = finding.locator("select.pii-label-select");
  await expect(label).toHaveValue("EMAIL");

  // Changing the concept only edits the local correction; nothing is trained.
  await label.selectOption("ORG");
  await expect(finding.locator("select.pii-label-select")).toHaveValue("ORG");
  await page.waitForTimeout(700);
  expect(state.trainTextCalls).toHaveLength(0);

  // Send is the single training trigger.
  const training = page.waitForRequest((req) =>
    req.url() === `${GUARD_ORIGIN}/train-text` && req.method() === "POST"
  );
  await page.click("#run");
  const request = await training;
  const payload = request.postDataJSON();

  expect(payload.text).toContain("alice@acme.org");
  expect(payload.corrected.map((f) => f.label)).toEqual(["ORG"]);
  expect(payload.predicted.map((f) => f.label)).toEqual(["EMAIL"]);
  expect(payload.action).toBe("relabel");

  // The status row reflects the new training step and offers undo.
  await expect(page.locator("#ft-text-step")).toHaveText("1");
  await expect(page.locator("#ft-text-loss")).toHaveText("0.4200");
  await expect(page.locator("#ft-undo-text")).toBeEnabled();
  await expect(page.locator("#ft-history-table tbody tr").first()).toContainText("relabel");
});

test("editor undo and redo move highlight edits without training", async ({ page }) => {
  const state = await mockGuard(page);
  await page.goto("/");
  await expect.poll(() => state.healthCalls).toBeGreaterThan(0);

  await page.fill("#chat-input", "Email alice@acme.org about the plan.");
  const finding = page.locator(".pii-editor").first();
  await expect(finding).toBeVisible();
  await expect(page.locator("#undo-pii")).toBeDisabled();

  await finding.locator("select.pii-label-select").selectOption("ORG");
  await expect(page.locator("#undo-pii")).toBeEnabled();

  await page.click("#undo-pii");
  await expect(finding.locator("select.pii-label-select")).toHaveValue("EMAIL");
  await expect(page.locator("#undo-pii")).toBeDisabled();
  await expect(page.locator("#redo-pii")).toBeEnabled();

  await page.click("#redo-pii");
  await expect(finding.locator("select.pii-label-select")).toHaveValue("ORG");

  // Keyboard shortcuts drive the same history.
  await page.focus("#chat-input");
  await page.keyboard.press("Control+z");
  await expect(finding.locator("select.pii-label-select")).toHaveValue("EMAIL");
  await page.keyboard.press("Control+Shift+z");
  await expect(finding.locator("select.pii-label-select")).toHaveValue("ORG");

  // Undo/redo only edits the local correction; Send still owns training.
  await page.waitForTimeout(700);
  expect(state.trainTextCalls).toHaveLength(0);
});

test("settings can undo the last fine-tuning step", async ({ page }) => {
  const state = await mockGuard(page);
  await page.goto("/");
  await expect.poll(() => state.healthCalls).toBeGreaterThan(0);

  // Create one real training step through the send-only contract.
  await page.fill("#chat-input", "Email bob@acme.org about the visit.");
  await expect(page.locator(".pii-editor").first()).toBeVisible();
  const training = page.waitForRequest((req) =>
    req.url() === `${GUARD_ORIGIN}/train-text` && req.method() === "POST"
  );
  await page.click("#run");
  await training;

  await page.click("#nav-settings");
  await expect(page.locator("#finetune-settings")).toBeVisible();
  await expect(page.locator("#ft-text-step")).toHaveText("1");
  await expect(page.locator("#ft-undo-text")).toBeEnabled();

  await page.click("#ft-undo-text");
  await expect.poll(() => state.undoCalls).toBe(1);
  await expect(page.locator("#ft-undo-text")).toBeDisabled();
});
