# agent-builder

Turns a short text description into a working, tool-calling agent.

Work in progress. Setup, design notes and the scenario output will be added here as the project is built.

## Progress

| | |
|---|---|
| Started | 28 Nov 2026, 10:10 |
| Time used | 1 h 44 min of a 2-3 h budget |
| Done | Config, mock tools, tool registry, spec validation, model adapter, spec builder, policy guard with the refund ceiling, runner loop |
| Checked against the real API | All three scenarios: order status, $30 refund, $200 refund |
| Next | Trace logging, then the scenario script |
| Not started | Bonus, final README |
| Tests | 157 passing, no network needed |
