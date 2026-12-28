# Changelog

Every push to `main` is released, and the last part of the version counts the commits. This file lists the changes by date.

## 2026-12-28

- Transfer learning between computers: `python -m atfpm.agent.server` pools the runs of its clients in an encrypted file, and
  `python -m atfpm.agent.client` connects to it. Uploads can be switched off while the updated model is still downloaded.
- Website and README: separate guides for working alone, clients, servers and developers.
- Website: the membership functions show the six PM2.5 categories of the US EPA air quality index.
- The name stands for Agentic Transfer Learning based Fuzzy Pattern Mining.
- The README is rewritten: installation, a quick start with its output, a guide to the pattern families, and the input files.
- Every public class and function has a description.
- `python -m atfpm.agent --history` names the right pattern family for tasks without a request.
- "Same as last time" refers to the right experiment, also if several started within one second.
- The experience of the agents records the pattern family and the thresholds of every run. Existing files are extended.
- Website: descriptions of all figures, an icon, and a readable marker in the dark theme.
- The style check and the tests of the prototype run on GitHub.
- Package page: links, keywords and classifiers.

First release: the project, formerly FANTOM and FATHOM, is published as `atfpm`.
