# Which Monitor Should Trigger Recovery?

YZV406E Robotics term project. Berkay Türk, Burak Emre Polat, Metin Furkan Amarat.

OpenVLA solves about half of the ten long tasks in LIBERO-Long. We keep the policy frozen, detect its
failures while it runs, and move the arm back so that it can try again. We ask which monitor should raise
the alarm, and whether it helps to choose the recovery by the kind of failure.
Primary reference: SAFE (NeurIPS 2025, [arXiv 2506.09937](https://arxiv.org/abs/2506.09937)).

- **[Report (PDF)](Report/report.pdf)**: method, results and limitations
- [Project proposal (PDF)](ProjectProposal/proposal_v3.pdf). The final system differs from it, see Section 3.4 of the report

## What is compared

| Configuration | Alarm | Recovery |
|---|---|---|
| `open_loop` | none | none |
| `backtrack` | M1, a probe on OpenVLA's hidden states | rewind |
| `full --always-rewind` | two rules on the robot's own sensors | rewind |
| `full` | the same two rules | by failure mode |
| `oracle` | true simulator state | by failure mode |

M2, a zero-shot vision-language model, was tested offline. It could not tell failures from normal steps,
so none of these configurations uses it.

## Code

| Folder | Contents |
|---|---|
| [`rollouts/`](rollouts/) | Runs the policy in LIBERO, saves every episode, and computes the statistics |
| [`monitor/`](monitor/) | M1 (training, thresholds, evaluation) and the sensor rules |
| [`recovery/`](recovery/) | The recovery controller: rewind, re-approach, re-prompt |
| [`diagnosis/`](diagnosis/) | M2, the failure labels from simulator state, and the oracle |
| [`Report/`](Report/) | Report source and figures |
| [`pilot_experiments/`](pilot_experiments/) | Colab setup script and the first pilot (README in Turkish) |

## Running it

Rollouts need an A100 on Google Colab: 4 workers on 80 GB, 2 on 40 GB. Mount Drive, then:

```bash
cd /content && git clone https://github.com/Bur8300/WALLAH-E.git && cd WALLAH-E
bash pilot_experiments/setup_openvla.sh
OUT=/content/drive/MyDrive/wallah-e
RUN="/content/venv/bin/python -m rollouts.launch --workers 4 --seeds 7 --tasks 0-9 --out $OUT"
$RUN                                          # open loop
$RUN --config full
$RUN --config full --always-rewind
$RUN --config oracle
$RUN --config backtrack --probes <folder>     # needs the M1 probes, see monitor/README.md
/content/venv/bin/python -m rollouts.stats --out $OUT --save $OUT/stats
```

Finished episodes are skipped when a command is run again. Details are in [`rollouts/README.md`](rollouts/README.md).

The tests need no GPU:

```bash
uv run --no-project --with pytest --with numpy --with scipy --with matplotlib python -m pytest
```
