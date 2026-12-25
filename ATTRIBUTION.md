# Attribution and licences (real-data version)

`data/real-full-1000.jsonl` and `data/real-pilot.jsonl` (a stratified 50-row
subset of the full set) contain recorded agent trajectories copied from the
sources below, with only the transformations listed in `scripts/build_real.py`
(tool_call_id/name pairing, terminal `finish` call rendered as assistant text,
and, where labelled `composite-real`, whole real trajectories from the same
repo chained in one session). No synthetic filler text was added.
8k/16k rows are real prefixes cut at a tool-turn boundary
(`prefix_truncated=true`, full length recorded), because full recorded
trajectories at those lengths essentially do not exist in these sources
(system+tools+issue alone is 5-10k tokens).

Every issue statement is a real GitHub issue. SWE-Hero rows whose issue text
was LLM-generated (`dataset` = R2E-Gym) are excluded; kept SWE-Hero rows take
their issues from SWE-Gym and SWE-rebench. Each row records its issue source
in `expected.issue_source`.

## Sources used
- **nebius/SWE-rebench-openhands-trajectories** (CC-BY-4.0).
  https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories
  Trajectories collected with OpenHands on real GitHub issues from
  nebius/SWE-rebench. Attribution: Nebius / SWE-rebench authors. Only rows
  with exit_status = submit are used.
- **aliomaxen76/SWE-Hero-openhands-trajectories** (CC-BY-4.0).
  https://huggingface.co/datasets/aliomaxen76/SWE-Hero-openhands-trajectories
  OpenHands trajectories; per-row `license` field records the source repo
  licence (MIT/Apache-2.0/BSD-3-Clause in scanned shards), preserved in each
  row's `expected.source_license_field`. Attribution: NVIDIA / SWE-Hero authors. Issue statements in kept rows
  originate from SWE-Gym (https://huggingface.co/datasets/SWE-Gym/SWE-Gym) and
  SWE-rebench (https://huggingface.co/datasets/nebius/SWE-rebench).

CC-BY-4.0 requires attribution, a licence link, and indicating changes:
https://creativecommons.org/licenses/by/4.0/. Changes are the transformations
above; message and tool-result content is otherwise unmodified.

## Checked but NOT used (no recorded trajectories)
- **tau2-bench** (sierra-research/tau2-bench, MIT, verified from upstream
  LICENSE 2026-12-19): upstream repo ships tasks, policies, DBs and gold
  actions, not recorded agent trajectories with tool results. Building rows
  would require running an agent + user simulator, so it is excluded from the
  "real" version rather than presented as recorded data. It remains a good
  source for a future recorded run.
- **BFCL** (gorilla-llm/Berkeley-Function-Calling-Leaderboard, Apache-2.0):
  multi-turn files ship questions, initial config and ground-truth calls, not
  recorded tool results. Executing its simulated APIs would generate results,
  not replay real ones, so excluded from the real pilot.

## AgentX timing and reply-length profile

`data/agentx-profile-062126.json` holds 1,001 quantiles each of per-request
output tokens and inter-turn idle time, computed from the main-agent requests
of `semianalysisai/cc-traces-weka-062126` (SemiAnalysis, Apache-2.0,
https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126). Only
these summary statistics are included, no trace content. `export_agentx.py`
uses them to set reply lengths and pacing in `agentx/`.

## Licence of the data

The trajectories in `data/` (and the AgentX traces in `agentx/` derived from them)
are shared under CC BY 4.0, the licence of both sources. The full licence text is
in [LICENSE-DATA](LICENSE-DATA); see also https://creativecommons.org/licenses/by/4.0/.
The Apache-2.0 [LICENSE](LICENSE) covers the scripts only, not the data.

## Citations

As requested by the sources:

Nebius SWE-rebench OpenHands trajectories:

```bibtex
@article{trofimova2025openhandstrajs,
  title={OpenHands Trajectories with Qwen3-Coder-480B-A35B-Instruct},
  author={Trofimova, Maria and Shevtsov, Anton and Ibragim, Badertdinov and Pyaev, Konstantin and Karasik, Simon and Golubev, Alexander},
  year={2025},
  journal={Nebius blog}
}
```

NVIDIA SWE-Hero OpenHands trajectories:

```bibtex
@article{ahmad2026swezerotohero,
  title={From SWE-ZERO to SWE-HERO: Execution-free to Execution-based Fine-tuning for Software Engineering Agents},
  author={Nikolai Ludwig, Wasi Uddin Ahmad, Somshubra Majumdar, Boris Ginsburg},
  year={2026},
  eprint={2604.01496},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2604.01496}
}
```
