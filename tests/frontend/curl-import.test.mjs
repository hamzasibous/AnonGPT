import test from "node:test";
import assert from "node:assert/strict";
import { parseCurlConfig, PROVIDER_PRESETS } from "../../src/llm-service.js";

test("Groq preset uses openai/gpt-oss-120b", () => {
  assert.equal(PROVIDER_PRESETS.groq.baseUrl, "https://api.groq.com/openai/v1");
  assert.equal(PROVIDER_PRESETS.groq.model, "openai/gpt-oss-120b");
});

test("parseCurlConfig extracts URL, Bearer key and model from a multiline curl", () => {
  const curl = `curl https://api.groq.com/openai/v1/chat/completions -s \\
-H "Content-Type: application/json" \\
-H "Authorization: Bearer gsk_TEST_TOKEN" \\
-d '{
"model": "openai/gpt-oss-120b",
"messages": [{
    "role": "user",
    "content": "Please briefly explain the importance of fast AI inference."
}]
}'`;
  assert.deepEqual(parseCurlConfig(curl), {
    provider: "groq",
    label: "Groq",
    baseUrl: "https://api.groq.com/openai/v1",
    apiKey: "gsk_TEST_TOKEN",
    model: "openai/gpt-oss-120b",
  });
});

test("parseCurlConfig handles --header/--data-raw and unknown endpoints", () => {
  const curl = `curl --request POST 'https://example.com/v1/chat/completions' \\
  --header 'Authorization: Bearer test-key-123' \\
  --data-raw '{"model":"my-model","stream":false}'`;
  assert.deepEqual(parseCurlConfig(curl), {
    provider: "custom",
    label: "",
    baseUrl: "https://example.com/v1",
    apiKey: "test-key-123",
    model: "my-model",
  });
});

test("parseCurlConfig returns null or partial results safely", () => {
  assert.equal(parseCurlConfig(""), null);
  const urlOnly = parseCurlConfig("curl https://example.com/v1");
  assert.equal(urlOnly.baseUrl, "https://example.com/v1");
  assert.equal(urlOnly.apiKey, "");
  assert.equal(urlOnly.model, "");
  const partial = parseCurlConfig(`curl https://api.groq.com/openai/v1/chat/completions -H 'Authorization: Bearer gsk_abc'`);
  assert.equal(partial.apiKey, "gsk_abc");
  assert.equal(partial.model, "");
});
