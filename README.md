# EcoSense Agents
**See markets early. Understand the players. Save adhesive.**

EcoSense Agents is a prototype for AI-supported market ecosystem analysis in the packaging industry. It is designed to help Robatech identify relevant market and regulatory signals, understand the players they affect, and spot changes that may influence adhesive consumption and CO₂ emissions.

The prototype focuses on traceable, decision-support information. AI assists with research and classification; people review important decisions, especially when new ecosystem players are suggested.

## Project scope

The initial prototype focuses on:
- **Regions:** EU focus countries (Germany, Italy, France, and Türkiye) and Northern USA.
- **End markets:** Food, pharmaceuticals, e-commerce, and packaging converting.
- **Technology themes:** Packaging material changes, cellulose-based joining, monomaterials, hot- and cool-melt adhesives, and alternative joining technologies.
- **Signal drivers:** Cost, regulation, and sustainability.
- **Scope boundaries:** The analysis focuses on packaging, particularly converting, and the Food, Pharma, and E-Commerce end markets. The woodworking market is excluded. Broad trend analysis is not a standalone focus; relevant developments are captured through signals, with particular attention to regulatory risks affecting the selected markets.

The prototype is intentionally limited in scope. It is not intended to provide exhaustive global coverage or statistically prove market trends. It aims to organize evidence and highlight signal clusters and changes between analysis runs.

## Planned agents

The first prototype is centered on two agents:

1. **Regulatory Agent** — identifies and classifies relevant regulatory developments, including regional differences such as EU rules and US state-level requirements.
2. **Ecosystem Actors Agent** — connects signals to relevant ecosystem players and player groups, and can suggest new players for human review.

The available project timeframe limits implementation to these two agents. New player suggestions should be confirmed by a designated reviewer before being treated as validated information.

## What a signal should capture

A signal record is intended to include evidence and classification details such as:

- Source and supporting quotation.
- Date and region of impact.
- Relevant ecosystem player and player group.
- Market trend and PESTEL classification, where available.
- Expected direction of adhesive demand: increase, decrease, or unclear.
- Review status, such as New Inbox, Mapped, or Forwarded.

Classification and conclusions should remain traceable to their sources. A signal should not be treated as confirmed solely because an AI agent produced it.

## Planned project structure

```
ecosense-agents/
├── pyproject.toml
├── README.md
├── .gitignore
├── .env.example
├── src/
│   └── ecosense_agents/
│       ├── __init__.py
│       ├── config.py
│       ├── agents/
│       ├── classification/
│       ├── models/
│       ├── sources/
│       ├── storage/
│       └── workflows/
├── data/
│   ├── demo/
│   └── curated_players/
├── scripts/
└── tests/
```

This is the intended structure for the growing prototype; folders and modules can be added as they are implemented. Python code intended for import should be organized as packages, typically with an `__init__.py` file. Data and documentation folders do not need to be Python packages.

## Getting started

1. Open the project in PyCharm and create or select a project virtual environment.
2. Add the application code under `src/ecosense_agents/` and mark `src/` as a **Sources Root** in PyCharm.
3. Once `pyproject.toml` is in place, install the project and its declared dependencies in the virtual environment.
4. Start with demo data and a small, repeatable run before connecting additional sources or a user interface.

The exact run command will be documented here when the demo entry point and dependency setup are implemented.

## Configuration and data safety

- Keep API keys, passwords, and other secrets in a local `.env` file or an approved secrets manager.
- Never commit `.env`, access tokens, passwords, or confidential customer data to GitHub.
- Use `.env.example` for variable names only; do not put real credentials in it.
- Use demo or otherwise approved data during development, and follow applicable privacy and security requirements.

## Development principles

- Use **Design Thinking** to clarify what users need and which problems are worth solving.
- Use **Agile** to decide how to deliver and improve the solution through small iterations.
- Prioritize relevant, evidence-backed signals over collecting the largest possible volume of data.
- Keep human review in the loop for uncertain classifications and player confirmation.
- Evaluate the prototype with documented sample checks and improve it based on feedback.

## Current status

This repository is being set up for an academic project prototype. The initial implementation should establish shared data models, source handling, classification logic, and a repeatable demo workflow before expanding functionality.