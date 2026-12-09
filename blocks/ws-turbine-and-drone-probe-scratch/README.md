# Turbine and drone probe (scratch)

Scratch: tests the inspection modules on the marketplace turbine (surfaces, defects, renders, plan) and reads the GLBs.

An [EsaSim](https://esacode.com/) blueprint block: it runs on a worker, in Python (`backend.py`, `def run(ctx)`).

| | |
|---|---|
| Block | `ws-turbine-and-drone-probe-scratch` · version 6 |
| Workspace | Gianluca De Novi's workspace |
| Author | Gianluca De Novi |
| Runs on | Any worker |

## Inputs

| Port | Type | Description |
|---|---|---|
| `in` Files | Files | Several connections. |

## Outputs

| Port | Type | Description |
|---|---|---|
| `files` Files | Files |  |
| `result` Result | Metrics (json) |  |

## Use it in EsaSim

In a workspace, open **Projects > Blocks > New block**, choose this kind of block, copy the ports and settings above and paste the code; or ask an AI assistant connected to EsaSim (MCP) to create it from this folder.
