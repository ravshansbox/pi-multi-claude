# pi-multi-claude

Multi-account Anthropic Claude routing extension for pi.

## Install

```bash
pi install npm:@ravshansbox/pi-multi-claude
```

Add `-l` to install it in project settings.

## Usage

Pi loads the extension from `./index.ts`. Run `/multi-claude` in the TUI to view saved Claude accounts, add a new account, switch the active account, or remove one. In other modes, `/multi-claude` shows an error instead.

For example, after adding two Claude accounts, open `/multi-claude`, move to the second account with `↑` or `↓`, and press `Enter` to switch pi to that account before continuing the session.

## Configuration

Set `MULTI_CLAUDE_DEBUG=1` to print debug logs to stderr.

## Development

```bash
pnpm install
pnpm run check
```

## Releases

A push to `main` that passes the release checks creates a release, even for docs or CI changes. Features and breaking changes keep their usual version bumps; other changes get a patch release. Rapid pushes can be combined into one release.
