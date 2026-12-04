#!/usr/bin/env node
/**
 * Sync generated ChatGPT & Codex plugin files from canonical repo sources:
 * - version & license: package.json (checked against Cargo.toml) -> plugins/forma/plugin.json
 * - Codex fallback manifest: plugins/forma/plugin.json -> plugins/forma/.codex-plugin/plugin.json
 * - Codex fallback MCP config: plugins/forma/mcp.json -> plugins/forma/.mcp.json
 * - Bundled Agent Skill: SKILL.md -> plugins/forma/skills/forma/SKILL.md
 *
 * Run `npm run sync:plugin` after bumping versions or editing SKILL.md / plugins/forma/plugin.json.
 * Pass `--check` to verify parity without modifying files.
 */

import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = join(__dirname, "..");
const PLUGIN_ROOT = join(ROOT, "plugins", "forma");
const CHECK_ONLY = process.argv.includes("--check");

function readText(filePath) {
  return readFileSync(filePath, "utf-8");
}

function syncFile(filePath, expected, label, drifted) {
  const current = readText(filePath);
  if (current === expected) return;
  if (CHECK_ONLY) {
    drifted.push(label);
  } else {
    writeFileSync(filePath, expected, "utf-8");
    console.log(`SYNCED: ${label}`);
  }
}

const pkg = JSON.parse(readText(join(ROOT, "package.json")));
const cargoToml = readText(join(ROOT, "Cargo.toml"));
const cargoVersionMatch = cargoToml.match(/\[workspace\.package\][\s\S]*?^version\s*=\s*"([^"]+)"/m);
if (!cargoVersionMatch) {
  throw new Error("Could not find [workspace.package] version in Cargo.toml");
}
if (pkg.version !== cargoVersionMatch[1]) {
  throw new Error(
    `Version mismatch: package.json (${pkg.version}) !== Cargo.toml (${cargoVersionMatch[1]})`
  );
}

const pluginPath = join(PLUGIN_ROOT, "plugin.json");
const plugin = JSON.parse(readText(pluginPath));
plugin.version = pkg.version;
plugin.license = pkg.license;

const codexPluginPath = join(PLUGIN_ROOT, ".codex-plugin", "plugin.json");
const codexPlugin = {
  name: plugin.name,
  version: plugin.version,
  description: plugin.description,
  author: plugin.author,
  homepage: plugin.homepage,
  repository: plugin.repository,
  license: plugin.license,
  keywords: plugin.keywords,
  skills: "./skills/",
  mcpServers: "./.mcp.json",
  interface: plugin.extensions?.["com.openai"]?.interface,
};

const mcp = JSON.parse(readText(join(PLUGIN_ROOT, "mcp.json")));
const legacyMcpPath = join(PLUGIN_ROOT, ".mcp.json");
const legacyMcp = {
  mcpServers: Object.fromEntries(
    Object.entries(mcp.mcpServers).map(([name, cfg]) => [
      name,
      {
        command: cfg.command,
        args: cfg.args,
        ...(cfg.env ? { env: cfg.env } : {}),
        ...(cfg.cwd ? { cwd: cfg.cwd } : {}),
      },
    ])
  ),
};

const rootSkill = readText(join(ROOT, "SKILL.md"));
const pluginSkillPath = join(PLUGIN_ROOT, "skills", "forma", "SKILL.md");

const drifted = [];
syncFile(pluginPath, `${JSON.stringify(plugin, null, 2)}\n`, "plugins/forma/plugin.json", drifted);
syncFile(
  codexPluginPath,
  `${JSON.stringify(codexPlugin, null, 2)}\n`,
  "plugins/forma/.codex-plugin/plugin.json",
  drifted
);
syncFile(legacyMcpPath, `${JSON.stringify(legacyMcp, null, 2)}\n`, "plugins/forma/.mcp.json", drifted);
syncFile(pluginSkillPath, rootSkill, "plugins/forma/skills/forma/SKILL.md", drifted);

if (CHECK_ONLY && drifted.length > 0) {
  console.error(
    `Plugin files out of sync (${drifted.join(", ")}). Run: npm run sync:plugin`
  );
  process.exit(1);
}

console.log(
  CHECK_ONLY
    ? `OK: plugin bundle in sync with v${pkg.version} and SKILL.md`
    : `OK: plugin bundle synced to v${pkg.version} and root SKILL.md`
);
