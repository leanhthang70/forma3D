import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { lstatSync, readdirSync, readFileSync } from "node:fs";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = join(__dirname, "..");
const PLUGIN_ROOT = join(ROOT, "plugins", "forma");

function readJson(filePath) {
  const st = lstatSync(filePath);
  assert.ok(st.isFile() && !st.isSymbolicLink(), `${filePath} must be a regular file`);
  return JSON.parse(readFileSync(filePath, "utf-8"));
}

function assertSingleLine(value, label, maxLen) {
  assert.equal(typeof value, "string", `${label} must be a string`);
  assert.ok(value.trim().length > 0, `${label} must be non-empty`);
  assert.ok(!/[\r\n]/.test(value), `${label} must fit on one line`);
  assert.ok(value.length <= maxLen, `${label} exceeds ${maxLen} chars (${value.length})`);
}

function assertHttpsUrl(value, label, maxLen = 1024) {
  assert.equal(typeof value, "string", `${label} must be a string`);
  assert.ok(value.length <= maxLen, `${label} exceeds ${maxLen} chars`);
  const parsed = new URL(value);
  assert.equal(parsed.protocol, "https:", `${label} must use HTTPS`);
  assert.ok(parsed.hostname.length > 0, `${label} must have a host`);
  assert.equal(parsed.username, "", `${label} must not embed credentials`);
  assert.equal(parsed.password, "", `${label} must not embed credentials`);
}

function relativeLuminance(hex) {
  assert.match(hex, /^#[0-9A-Fa-f]{6}$/, `invalid hex color: ${hex}`);
  const channels = [1, 3, 5].map((i) => {
    const s = parseInt(hex.slice(i, i + 2), 16) / 255;
    return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2];
}

function contrastRatio(hexA, hexB) {
  const l1 = relativeLuminance(hexA);
  const l2 = relativeLuminance(hexB);
  const lighter = Math.max(l1, l2);
  const darker = Math.min(l1, l2);
  return (lighter + 0.05) / (darker + 0.05);
}

function resolveInside(baseDir, relPath, label) {
  assert.equal(typeof relPath, "string", `${label} must be a string`);
  assert.ok(relPath.startsWith("./"), `${label} must be ./-prefixed: ${relPath}`);
  assert.ok(!relPath.includes(".."), `${label} must not contain '..': ${relPath}`);
  const resolved = resolve(baseDir, relPath);
  const rel = relative(baseDir, resolved);
  assert.ok(!rel.startsWith("..") && !rel.startsWith("/"), `${label} escapes base directory`);
  return resolved;
}

function assertSquareSvgIcon(filePath, label) {
  const st = lstatSync(filePath);
  assert.ok(st.isFile() && !st.isSymbolicLink(), `${label} must be a regular file`);
  assert.ok(st.size > 0 && st.size <= 5 * 1024 * 1024, `${label} size must be 1B..5MiB`);
  const svg = readFileSync(filePath, "utf-8");
  assert.ok(svg.includes("<svg"), `${label} must contain <svg>`);
  const vb = svg.match(/viewBox=["']\s*0\s+0\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s*["']/);
  assert.ok(vb, `${label} must declare a square viewBox`);
  const vbW = Number(vb[1]);
  const vbH = Number(vb[2]);
  assert.equal(vbW, vbH, `${label} viewBox must be square (${vbW}x${vbH})`);
  assert.ok(vbW >= 48, `${label} viewBox must be at least 48x48 (${vbW})`);
  const wMatch = svg.match(/\bwidth=["'](\d+(?:\.\d+)?)["']/);
  const hMatch = svg.match(/\bheight=["'](\d+(?:\.\d+)?)["']/);
  assert.ok(wMatch && hMatch, `${label} must declare numeric width and height`);
  assert.equal(Number(wMatch[1]), Number(hMatch[1]), `${label} width/height must be square`);
  assert.ok(Number(wMatch[1]) >= 48, `${label} dimensions must be at least 48x48`);
}

// 0. Load canonical repo metadata
const pkg = readJson(join(ROOT, "package.json"));
const cargoToml = readFileSync(join(ROOT, "Cargo.toml"), "utf-8");
const cargoVersionMatch = cargoToml.match(/\[workspace\.package\][\s\S]*?^version\s*=\s*"([^"]+)"/m);
assert.ok(cargoVersionMatch, "Cargo.toml [workspace.package] version found");
assert.equal(pkg.version, cargoVersionMatch[1], "package.json and Cargo.toml versions match");

// 1. Validate repo marketplace catalog (.agents/plugins/marketplace.json)
const marketplace = readJson(join(ROOT, ".agents", "plugins", "marketplace.json"));
assertSingleLine(marketplace.name, "marketplace.name", 64);
assertSingleLine(marketplace.interface?.displayName, "marketplace.interface.displayName", 64);
assert.ok(Array.isArray(marketplace.plugins) && marketplace.plugins.length >= 1, "marketplace.plugins non-empty");
const entry = marketplace.plugins.find((p) => p.name === "forma");
assert.ok(entry, "marketplace contains forma plugin entry");
assert.equal(entry.source?.source, "local", "marketplace source must be local");
assert.equal(resolveInside(ROOT, entry.source.path, "marketplace source.path"), PLUGIN_ROOT);
assert.ok(
  ["NOT_AVAILABLE", "AVAILABLE", "INSTALLED_BY_DEFAULT"].includes(entry.policy?.installation),
  `invalid policy.installation: ${entry.policy?.installation}`
);
assert.ok(
  ["ON_INSTALL", "ON_USE"].includes(entry.policy?.authentication),
  `invalid policy.authentication: ${entry.policy?.authentication}`
);
assertSingleLine(entry.category, "marketplace plugin category", 64);

// 2. Validate portable Agent Plugins 1.0.0 manifest (plugins/forma/plugin.json)
const plugin = readJson(join(PLUGIN_ROOT, "plugin.json"));
assert.equal(plugin.$schema, "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json");
const allowedPluginKeys = new Set([
  "$schema",
  "name",
  "version",
  "description",
  "author",
  "homepage",
  "repository",
  "license",
  "keywords",
  "extensions",
]);
for (const key of Object.keys(plugin)) {
  assert.ok(allowedPluginKeys.has(key), `unexpected top-level key in plugin.json: ${key}`);
}
assert.equal(plugin.name, entry.name, "plugin.json name must match marketplace entry name");
assert.match(plugin.name, /^(?!.*(?:--|\.\.))[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?$/);
assert.match(plugin.name, /^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/);
assert.equal(plugin.version, pkg.version, "plugin.json version matches package.json (run: npm run sync:plugin)");
assert.match(plugin.version, /^\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?$/);
assert.ok(typeof plugin.description === "string" && plugin.description.trim().length > 0 && plugin.description.length <= 1024);
assert.equal(typeof plugin.author, "object");
for (const key of Object.keys(plugin.author)) {
  assert.ok(["name", "email", "url"].includes(key), `unexpected author key: ${key}`);
}
assertSingleLine(plugin.author.name, "author.name", 120);
assertHttpsUrl(plugin.author.url, "author.url", 2048);
assertHttpsUrl(plugin.homepage, "homepage", 2048);
assertHttpsUrl(plugin.repository, "repository", 2048);
assert.equal(plugin.license, pkg.license, "plugin.json license matches package.json");
assert.ok(Array.isArray(plugin.keywords) && plugin.keywords.length > 0 && plugin.keywords.length <= 25);

const iface = plugin.extensions?.["com.openai"]?.interface;
assert.ok(iface && typeof iface === "object", "extensions['com.openai'].interface present");
assertSingleLine(iface.displayName, "interface.displayName", 30);
assertSingleLine(iface.shortDescription, "interface.shortDescription", 30);
assert.ok(typeof iface.longDescription === "string" && iface.longDescription.trim().length > 0 && iface.longDescription.length <= 4000);
assertSingleLine(iface.developerName, "interface.developerName", 80);
assertSingleLine(iface.category, "interface.category", 64);
assert.equal(iface.category, entry.category, "interface.category matches marketplace category");
assert.ok(Array.isArray(iface.capabilities) && iface.capabilities.length <= 20);
for (const cap of iface.capabilities) {
  assertSingleLine(cap, "interface.capabilities[]", 120);
}
assertHttpsUrl(iface.websiteURL, "interface.websiteURL", 1024);
assertHttpsUrl(iface.supportURL, "interface.supportURL", 1024);

assert.ok(Array.isArray(iface.defaultPrompt) && iface.defaultPrompt.length >= 1 && iface.defaultPrompt.length <= 3);
const seenPrompts = new Set();
for (const prompt of iface.defaultPrompt) {
  assertSingleLine(prompt, "interface.defaultPrompt[]", 128);
  assert.ok(!prompt.includes("@"), `starter prompt must not contain @mention: ${prompt}`);
  const norm = prompt.trim().replace(/\s+/g, " ").toLowerCase();
  assert.ok(!seenPrompts.has(norm), `duplicate starter prompt: ${prompt}`);
  seenPrompts.add(norm);
}

assert.ok(contrastRatio(iface.brandColor, "#FFFFFF") >= 2.0, "brandColor contrast >= 2:1 against white");
assert.ok(contrastRatio(iface.brandColorDark, "#212121") >= 2.0, "brandColorDark contrast >= 2:1 against #212121");

for (const field of ["composerIcon", "composerIconDark", "logo", "logoDark"]) {
  const iconPath = resolveInside(PLUGIN_ROOT, iface[field], `interface.${field}`);
  assertSquareSvgIcon(iconPath, `interface.${field}`);
}

// 3. Validate Codex compatibility fallback (.codex-plugin/plugin.json) & lockstep parity
const codexDirEntries = readdirSync(join(PLUGIN_ROOT, ".codex-plugin"));
assert.deepEqual(codexDirEntries, ["plugin.json"], ".codex-plugin/ must contain only plugin.json");
const codexManifest = readJson(join(PLUGIN_ROOT, ".codex-plugin", "plugin.json"));
assert.equal(codexManifest.$schema, undefined, ".codex-plugin/plugin.json omits Agent Plugins $schema");
for (const field of ["name", "version", "description", "author", "homepage", "repository", "license", "keywords"]) {
  assert.deepEqual(
    codexManifest[field],
    plugin[field],
    `.codex-plugin/plugin.json ${field} matches root plugin.json (run: npm run sync:plugin)`
  );
}
assert.deepEqual(
  codexManifest.interface,
  iface,
  ".codex-plugin/plugin.json interface matches extensions.com.openai.interface (run: npm run sync:plugin)"
);
const skillsDir = resolveInside(PLUGIN_ROOT, codexManifest.skills, ".codex-plugin skills");
assert.ok(lstatSync(skillsDir).isDirectory(), "skills path is a directory");
const legacyMcpPath = resolveInside(PLUGIN_ROOT, codexManifest.mcpServers, ".codex-plugin mcpServers");
assert.ok(lstatSync(legacyMcpPath).isFile(), "mcpServers path is a regular file");

// 4. Validate portable mcp.json and legacy .mcp.json + live stdio MCP bin resolution
const mcp = readJson(join(PLUGIN_ROOT, "mcp.json"));
assert.deepEqual(Object.keys(mcp).sort(), ["$schema", "mcpServers"], "mcp.json top-level keys strictly match schema");
assert.equal(mcp.$schema, "https://agent-plugins.org/schemas/1.0.0/mcp.schema.json");
const stdioServer = mcp.mcpServers?.forma;
assert.ok(stdioServer && typeof stdioServer === "object", "mcp.json defines mcpServers.forma");
for (const key of Object.keys(stdioServer)) {
  assert.ok(["type", "command", "args", "env", "cwd"].includes(key), `unexpected stdioServer key: ${key}`);
}
assert.equal(stdioServer.type, "stdio");
assert.equal(stdioServer.command, "npx");
assert.deepEqual(stdioServer.args, ["-y", "-p", "forma-3d", "forma-3d-mcp"]);

const legacyMcp = readJson(legacyMcpPath);
assert.deepEqual(Object.keys(legacyMcp), ["mcpServers"]);
assert.equal(legacyMcp.mcpServers?.forma?.command, stdioServer.command);
assert.deepEqual(legacyMcp.mcpServers?.forma?.args, stdioServer.args);

const binName = stdioServer.args[stdioServer.args.length - 1];
assert.ok(pkg.bin[binName], `package.json exposes bin '${binName}'`);
const resolvedMcpBin = join(ROOT, pkg.bin[binName]);
assert.ok(lstatSync(resolvedMcpBin).isFile(), `resolved MCP bin exists: ${resolvedMcpBin}`);

// Live stdio JSON-RPC handshake on the exact bin declared in mcp.json
const handshake = await new Promise((resolvePromise, reject) => {
  const child = spawn(process.execPath, [resolvedMcpBin], { stdio: ["pipe", "pipe", "pipe"] });
  let out = "";
  let err = "";
  child.stdout.on("data", (d) => (out += d.toString()));
  child.stderr.on("data", (d) => (err += d.toString()));
  child.on("error", reject);
  child.on("close", (code) => {
    if (code !== 0) return reject(new Error(`MCP exited ${code}: ${err}`));
    resolvePromise(out.trim().split("\n").map((line) => JSON.parse(line)));
  });
  const reqs = [
    { jsonrpc: "2.0", id: 1, method: "initialize", params: {} },
    { jsonrpc: "2.0", id: 2, method: "tools/list", params: {} },
  ];
  child.stdin.write(reqs.map((r) => JSON.stringify(r)).join("\n") + "\n");
  child.stdin.end();
});
assert.equal(handshake.length, 2);
assert.deepEqual(
  handshake[1].result.tools.map((t) => t.name).sort(),
  ["eval", "export", "inspect", "tx"],
  "MCP server exposes the 4 Forma tools"
);

// 5. Validate packaged Agent Skill (plugins/forma/skills/forma/SKILL.md) + zero drift vs root SKILL.md
const rootSkillPath = join(ROOT, "SKILL.md");
const pluginSkillPath = join(PLUGIN_ROOT, "skills", "forma", "SKILL.md");
const skillStat = lstatSync(pluginSkillPath);
assert.ok(skillStat.isFile() && !skillStat.isSymbolicLink(), "plugin SKILL.md must be a regular file");
const rootSkillText = readFileSync(rootSkillPath, "utf-8");
const pluginSkillText = readFileSync(pluginSkillPath, "utf-8");
assert.equal(
  pluginSkillText,
  rootSkillText,
  "plugins/forma/skills/forma/SKILL.md must stay in sync with root SKILL.md (run: npm run sync:plugin)"
);

const fmMatch = pluginSkillText.match(/^---\r?\n([\s\S]*?)\r?\n---/);
assert.ok(fmMatch, "plugin SKILL.md must start with YAML frontmatter");
const nameMatch = fmMatch[1].match(/^name:\s*(.+)$/m);
const descMatch = fmMatch[1].match(/^description:\s*(.+)$/m);
assert.equal(nameMatch?.[1]?.trim(), "forma", "skill frontmatter name must match folder name 'forma'");
assert.ok(descMatch?.[1]?.trim().length > 0 && descMatch[1].trim().length <= 1024, "skill description 1..1024 chars");

console.log(
  "PASS: ChatGPT/Codex plugin (.agents/plugins/marketplace.json, Agent Plugins 1.0.0 + .codex-plugin fallback, icons, SKILL.md parity, stdio MCP)"
);
