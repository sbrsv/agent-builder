# agent-builder

Turns a short text description into a working, tool-calling agent.

Work in progress. Setup, design notes and the scenario output will be added here as the project is built.

## Progress

| | |
|---|---|
| Started | 28 Nov 2026, 10:10 |
| Time used | 1 h 31 min of a 2-3 h budget |
| Done | Config, mock tools, tool registry, spec validation, model adapter, spec builder, policy guard with the refund ceiling |
| Checked against the real API | Spec building and a tool-calling turn both work |
| Next | Runner loop with step limit and deadline |
| Not started | Trace logging, scenarios |
| Tests | 141 passing, no network needed |
